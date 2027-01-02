"""前日予想の詳細（CSV・Excel・PDF用HTML）を作る.
使い方: python3 analysis/tools/yosou_prev.py YYYYMMDD 競馬場 <notes.json> <出力HTMLのパス(拡張子なし)>
  notes.json: {"1": "1Rのコメント", ...}
  その後 node analysis/tools/yosou_pdf_render.js <同じパス> で PDF にする.
"""
import html, json, re, sys
from pathlib import Path
import pandas as pd
A = Path(__file__).resolve().parents[1]
date, C, notes_path, outp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
NOTES = {int(k): v for k, v in json.load(open(notes_path, encoding="utf-8")).items()}
p = pd.read_csv(A / f"out/pred2_{date}_{C}.csv", encoding="utf-8-sig")
a = pd.read_csv(A / f"out/ab_{date}_{C}.csv", encoding="utf-8-sig")[["レース番号", "馬番", "能力値", "能力値順", "近走数"]].rename(columns={"レース番号": "レース"})
hs = pd.read_csv(A / "out/horse_style.csv", encoding="utf-8-sig")[["馬名", "脚質"]].drop_duplicates("馬名")
rl = pd.read_csv(A.parent / f"data/entries/{date}_racelist.csv", encoding="utf-8-sig")
rl = rl[rl["競馬場"] == C][["レース番号", "発走時刻", "頭数"]].rename(columns={"レース番号": "レース"})
m = p.merge(a, on=["レース", "馬番"], how="left").merge(hs, on="馬名", how="left")
m["能力値(メンバー平均との差)"] = (m["能力値"] - m.groupby("レース")["能力値"].transform("mean")).round(1)

def flags(x):
    f = []; o = x["補正オッズ"]
    if x["想定人気"] == 1: f.append(f"1番人気・能力値{int(x['能力値順'])}位" + ("（勝ちにくい形）" if x["能力値順"] >= 4 else ""))
    if x["近走数"] == 0: f.append("地方実績なし")
    if 3 <= o < 5 and x["能力値(メンバー平均との差)"] < 0: f.append("3〜5倍で能力値がメンバー平均未満→割引")
    if 10 <= o < 20 and x["能力値"] >= 50: f.append("中穴で能力値＋→穴候補")
    if o >= 50 and x["能力値"] < 50: f.append("50倍以上で能力値−→消し")
    return " / ".join(f)
m["傾向メモ"] = m.apply(flags, axis=1)
cols = ["レース", "レース名", "距離", "印", "馬番", "馬名", "騎手", "脚質", "想定人気", "補正オッズ", "勝率%", "補正勝率%", "3着内率%", "期待値(補正)",
        "能力値", "能力値順", "能力値(メンバー平均との差)", "前走", "クラス変化", "近4走平均着順", "指数順", "位置取り", "過小評価候補", "注記", "傾向メモ"]
horse = m[cols].rename(columns={"補正オッズ": "想定オッズ", "補正勝率%": "補正勝率%(モデル)"}).sort_values(["レース", "想定人気"])
horse["能力値"] = horse["能力値"].round(1)
rows = []
for r, g in m.groupby("レース"):
    ar = str(g["荒れ判定"].dropna().iloc[0]); mm = re.search(r"【(.)】推定万馬券率(\d+)%・上位4人気決着(\d+)%", ar)
    km = str(g["買い目"].dropna().iloc[0])
    g = g.sort_values("想定人気"); f = g.iloc[0]; d = g[g["印"] == "◎"].iloc[0]
    kesi = ", ".join(str(int(x)) for x in g[(g["補正オッズ"] >= 50) & (g["能力値"] < 50)]["馬番"])
    ana = ", ".join(f"{int(x.馬番)}{x.馬名}" for x in g[(g["補正オッズ"] >= 10) & (g["補正オッズ"] < 20) & (g["能力値"] >= 50)].itertuples())
    rows.append({"レース": r, "レース名": g["レース名"].iloc[0], "距離": g["距離"].iloc[0], "荒れ判定": mm.group(1), "推定万馬券率%": int(mm.group(2)), "上位4人気決着%": int(mm.group(3)),
                 "◎": f"{int(d.馬番)} {d.馬名}", "◎勝率%": d["補正勝率%"], "想定1番人気": f"{int(f.馬番)} {f.馬名}", "1番人気の能力値順位": int(f.能力値順),
                 "馬単(1番人気→想定2〜5番人気)": f"{int(f.馬番)} → " + ",".join(str(int(x)) for x in g.iloc[1:5]["馬番"]),
                 "モデルの買い目": km, "中穴候補(10〜20倍・能力値＋)": ana, "消し(50倍以上・能力値−)": kesi, "コメント": NOTES.get(r, "")})
race = pd.DataFrame(rows).merge(rl, on="レース", how="left")
race = race[["レース", "発走時刻"] + [c for c in race.columns if c not in ("レース", "発走時刻")]]
base = A / f"out/予想詳細_{date}_{C}"
horse.to_csv(f"{base}_馬別.csv", index=False, encoding="utf-8-sig"); race.to_csv(f"{base}_レース別.csv", index=False, encoding="utf-8-sig")
with pd.ExcelWriter(f"{base}.xlsx", engine="openpyxl") as w:
    race.to_excel(w, sheet_name="レース別", index=False); horse.to_excel(w, sheet_name="馬別", index=False)
    for ws in w.book.worksheets:
        ws.freeze_panes = "B2"
        for col in ws.columns:
            L = max(len(str(c.value)) if c.value is not None else 0 for c in col); ws.column_dimensions[col[0].column_letter].width = min(max(8, L * 1.6), 60)

# ---- HTML ----
e = lambda s: "" if pd.isna(s) else html.escape(str(s))
def t(x): x = int(x); return f"{x//100}:{x%100:02d}"
css = (Path(__file__).parent / "yosou_prev.css").read_text(encoding="utf-8")
y, mo, dd = int(date[:4]), int(date[4:6]), int(date[6:])
wd = "月火水木金土日"[pd.Timestamp(date).weekday()]
P = [f"<html><head><meta charset='utf-8'><link href='https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;700&display=block' rel='stylesheet'><style>{css}</style></head><body>"]
P.append(f"<h1>{y}年{mo}月{dd}日（{wd}）{C} 予想（前日）</h1><div class='sub'>前日の出馬表・モデル・能力値による／オッズは想定値（当日の実オッズではありません）</div>")
P.append("<div class='note'><b>使った傾向（名古屋 2026年9〜12月の検証）</b><ol class='rule'>"
         "<li>1番人気は1着固定（荒れ判定でも馬単1→2〜5番人気の回収率85〜88%）</li>"
         "<li>1番人気の能力値がメンバー内4位以下なら勝率33%（1位なら52%）</li>"
         "<li>3〜5倍で能力値がメンバー平均未満は割引（回収率58%）</li>"
         "<li>10〜20倍の中穴は能力値＋を選ぶ（回収率96%・3着内率34%）</li>"
         "<li>50倍以上で能力値−は消し（回収率36%）</li></ol>"
         "<b>1/2の反省</b>：名古屋は昼前のオッズが票の少なさで大きくゆがみ、11:58から確定までに12R中7Rで1番人気が入れ替わった。<b>当日のルール判定は発走直前のオッズで行う</b>。"
         "中央からの転入馬・地方実績なしの馬は、モデルと能力値が実力を測れていない。</div>")
P.append("<h2>レース一覧</h2><table><tr><th>R</th><th>発走</th><th>レース名</th><th>距離</th><th>荒れ</th><th>万馬券率</th><th>◎（勝率）</th><th>想定1番人気（能力値順位）</th><th>馬単</th><th>消し</th></tr>")
for r in race.itertuples(index=False):
    d = r._asdict() if hasattr(r, "_asdict") else None
for _, r in race.iterrows():
    P.append(f"<tr><td class='n'><b>{r['レース']}</b></td><td>{t(r['発走時刻'])}</td><td>{e(r['レース名'])[:14]}</td><td class='n'>{r['距離']}m</td><td><span class='tag {r['荒れ判定']}'>{r['荒れ判定']}</span></td><td class='n'>{r['推定万馬券率%']}%</td>"
             f"<td>{e(r['◎'])}（{r['◎勝率%']:.0f}%）</td><td>{e(r['想定1番人気'])}（{r['1番人気の能力値順位']}位）</td><td>{e(r['馬単(1番人気→想定2〜5番人気)'])}</td><td>{e(r['消し(50倍以上・能力値−)'])}</td></tr>")
P.append("</table><div style='page-break-after:always'></div>")
for _, r in race.iterrows():
    g = horse[horse["レース"] == r["レース"]]
    P.append(f"<div class='race'><div class='rh'><span><b>{r['レース']}R {e(r['レース名'])}</b>　{r['距離']}m・{len(g)}頭・発走 {t(r['発走時刻'])}</span>"
             f"<span><span class='tag {r['荒れ判定']}'>荒れ判定 {r['荒れ判定']}</span> 万馬券率{r['推定万馬券率%']}%・上位4人気決着{r['上位4人気決着%']}%</span></div>")
    P.append(f"<div class='info'><b>モデルの買い目:</b> {e(r['モデルの買い目'])}<br><b>馬単（1番人気→2〜5番人気）:</b> {e(r['馬単(1番人気→想定2〜5番人気)'])}"
             + (f"　<b>中穴候補:</b> {e(r['中穴候補(10〜20倍・能力値＋)'])}" if r['中穴候補(10〜20倍・能力値＋)'] else "") + (f"　<b>消し:</b> {e(r['消し(50倍以上・能力値−)'])}" if r['消し(50倍以上・能力値−)'] else "") + "</div>")
    P.append("<table><tr><th>印</th><th>馬番</th><th>馬名</th><th>騎手</th><th>脚質</th><th>想定<br>人気</th><th>想定<br>オッズ</th><th>勝率<br>(補正)</th><th>3着内率</th><th>期待値</th><th>能力値</th><th>順</th><th>平均差</th><th>前走</th><th>傾向メモ</th></tr>")
    for _, h in g.iterrows():
        mm = e(h["傾向メモ"]); cls = "kesi" if "消し" in mm else "ana" if "穴候補" in mm else "wari" if ("割引" in mm or "勝ちにくい" in mm or "実績なし" in mm) else ""
        w = h["補正勝率%(モデル)"]
        P.append(f"<tr class='{cls}'><td class='mk'>{e(h['印'])}</td><td class='n'><b>{h['馬番']}</b></td><td>{e(h['馬名'])}</td><td>{e(h['騎手'])}</td><td>{e(h['脚質'])}</td>"
                 f"<td class='n'>{h['想定人気']}</td><td class='n'>{h['想定オッズ']:.1f}</td><td class='n'><span class='bar' style='width:{min(w,90)*0.35:.0f}px'></span>{w:.1f}%</td><td class='n'>{h['3着内率%']:.0f}%</td><td class='n'>{h['期待値(補正)']:.2f}</td>"
                 f"<td class='n'>{h['能力値']:.1f}</td><td class='n'>{int(h['能力値順'])}</td><td class='n'>{h['能力値(メンバー平均との差)']:+.1f}</td><td>{e(h['前走'])}</td><td class='memo'>{mm}</td></tr>")
    P.append(f"</table><div class='cm'>{e(r['コメント'])}</div></div>")
P.append("</body></html>")
Path(outp + ".html").write_text("".join(P), encoding="utf-8")
print("ok", base)

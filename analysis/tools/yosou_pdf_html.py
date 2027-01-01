import pandas as pd, html, sys
O="/home/user/keiba/analysis/out/"
race=pd.read_csv(O+"予想詳細_20270102_名古屋_レース別.csv",encoding="utf-8-sig")
horse=pd.read_csv(O+"予想詳細_20270102_名古屋_馬別.csv",encoding="utf-8-sig")
race.columns=[c if c.isidentifier() else f"_{i+1}" for i,c in enumerate(race.columns)]
horse.columns=[c if c.isidentifier() else f"_{i+1}" for i,c in enumerate(horse.columns)]
print(list(race.columns),list(horse.columns))
e=lambda s:"" if pd.isna(s) else html.escape(str(s))
def t(x): x=int(x); return f"{x//100}:{x%100:02d}"
css="""
@page{size:A4;margin:11mm 10mm}
body{font-family:'Noto Sans JP','WenQuanYi Zen Hei',sans-serif;font-size:8.6pt;color:#1d2433;margin:0}
h1{font-size:17pt;margin:0 0 2px}.sub{color:#5b6475;margin-bottom:8px}
h2{font-size:10.5pt;margin:10px 0 4px;border-left:4px solid #2f5fb3;padding-left:6px}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #dfe3ea;padding:2.5px 4px;text-align:left;vertical-align:middle;white-space:nowrap}td.memo,td.wrap{white-space:normal}
th{background:#eef2f8;font-weight:700;font-size:7.8pt;white-space:nowrap}td.n{text-align:right;white-space:nowrap}
.rule li{margin:1px 0}.note{background:#fff7e0;border:1px solid #f0d890;padding:5px 8px;border-radius:4px;margin:6px 0}
.race{page-break-inside:avoid;margin-bottom:12px}
.rh{display:flex;justify-content:space-between;align-items:baseline;background:#2f5fb3;color:#fff;padding:4px 8px;border-radius:4px 4px 0 0}
.rh b{font-size:11pt}.tag{display:inline-block;padding:0 7px;border-radius:8px;font-weight:700;font-size:8.5pt;line-height:1.5}
.荒{background:#d8453b;color:#fff}.中{background:#e9a23b;color:#fff}.堅{background:#3c9a5f;color:#fff}
.info{background:#f5f7fb;padding:4px 8px;font-size:8pt;line-height:1.5}
.mk{font-weight:700;color:#2f5fb3;text-align:center}.fav td{background:#fbfcff}
.kesi td{color:#9aa1ad}.ana td.memo{color:#b34a00;font-weight:700}.wari td.memo{color:#a02020}
.bar{display:inline-block;height:6px;background:#2f5fb3;border-radius:2px;vertical-align:middle;margin-right:3px}
.cm{font-size:8pt;padding:3px 8px;border-left:3px solid #e9a23b;background:#fffbf0}
"""
p=[f"<html><head><meta charset='utf-8'><link href='https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;700&display=block' rel='stylesheet'><style>{css}</style></head><body>"]
p.append("<h1>2027年1月2日（土）名古屋 予想</h1><div class='sub'>1/1 23時台時点の出馬表・モデル・能力値による／オッズは想定値（当日の実オッズではありません）／取消: 7R 11 メイショウハネウマ</div>")
p.append("<div class='note'><b>使った傾向（名古屋 2026年9〜12月の検証）</b><ol class='rule'>"
 "<li>1番人気は1着固定（荒れ判定でも馬単1→2〜5番人気の回収率85〜88%）</li>"
 "<li>1番人気の能力値がメンバー内4位以下なら勝率33%（1位なら52%）</li>"
 "<li>3〜5倍で能力値がメンバー平均未満は割引（回収率58%）</li>"
 "<li>10〜20倍の中穴は能力値＋を選ぶ（回収率96%・3着内率34%）</li>"
 "<li>50倍以上で能力値−は消し（回収率36%）</li></ol>能力値＝偏差値（50が全馬の平均）。件数の少ない区分は参考程度です。</div>")
p.append("<h2>レース一覧</h2><table><tr><th>R</th><th>発走</th><th>レース名</th><th>距離</th><th>荒れ</th><th>万馬券率</th><th>◎（勝率）</th><th>想定1番人気（能力値順位）</th><th>馬単</th><th>消し</th></tr>")
for r in race.itertuples():
    p.append(f"<tr><td class='n'><b>{r.レース}</b></td><td>{t(r.発走時刻)}</td><td>{e(r.レース名)}</td><td class='n'>{r.距離}m</td><td><span class='tag {r.荒れ判定}'>{r.荒れ判定}</span></td><td class='n'>{r._6}%</td>"
             f"<td>{e(r._8)}（{r._9:.0f}%）</td><td>{e(r.想定1番人気)}（{r._11}位）</td><td>{e(r._12)}</td><td>{e(r._15)}</td></tr>")
p.append("</table>")
p.append("<div style='page-break-after:always'></div>")
for r in race.itertuples():
    g=horse[horse["レース"]==r.レース].sort_values("想定人気")
    p.append(f"<div class='race'><div class='rh'><span><b>{r.レース}R {e(r.レース名)}</b>　{r.距離}m・{len(g)}頭・発走 {t(r.発走時刻)}</span>"
             f"<span><span class='tag {r.荒れ判定}'>荒れ判定 {r.荒れ判定}</span> 万馬券率{r._6}%・上位4人気決着{r._7}%</span></div>")
    p.append(f"<div class='info'><b>モデルの買い目:</b> {e(r.モデルの買い目)}<br><b>馬単（1番人気→2〜5番人気）:</b> {e(r._12)}"
             + (f"　<b>中穴候補:</b> {e(r._14)}" if not pd.isna(r._14) else "") + (f"　<b>消し:</b> {e(r._15)}" if not pd.isna(r._15) else "")+"</div>")
    p.append("<table><tr><th>印</th><th>馬番</th><th>馬名</th><th>騎手</th><th>脚質</th><th>想定<br>人気</th><th>想定<br>オッズ</th><th>勝率<br>(補正)</th><th>3着内率</th><th>期待値</th><th>能力値</th><th>順</th><th>平均差</th><th>前走</th><th>傾向メモ</th></tr>")
    for h in g.itertuples():
        m=e(h.傾向メモ); cls=("kesi" if "消し" in m else "ana" if "穴候補" in m else "wari" if "割引" in m or "勝率低下" in m else "")+(" fav" if h.想定人気==1 else "")
        w=h._12; d=h._17
        p.append(f"<tr class='{cls}'><td class='mk'>{e(h.印)}</td><td class='n'><b>{h.馬番}</b></td><td>{e(h.馬名)}</td><td>{e(h.騎手)}</td><td>{e(h.脚質)}</td>"
                 f"<td class='n'>{h.想定人気}</td><td class='n'>{h.想定オッズ:.1f}</td><td class='n'><span class='bar' style='width:{min(w,90)*0.35:.0f}px'></span>{w:.1f}%</td><td class='n'>{h._13:.0f}%</td><td class='n'>{h._14:.2f}</td>"
                 f"<td class='n'>{h.能力値:.1f}</td><td class='n'>{int(h.能力値順)}</td><td class='n'>{d:+.1f}</td><td>{e(h.前走)}</td><td class='memo'>{m}</td></tr>")
    p.append(f"</table><div class='cm'>{e(r.コメント)}</div></div>")
p.append("</body></html>")
open(sys.argv[1]+".html","w").write("".join(p))

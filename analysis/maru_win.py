"""○（対抗）が勝つレースの特徴: 過去の前日予想ファイル (out/pred2_<日付>_<場>.csv) と結果を突き合わせる.
使い方: python3 analysis/maru_win.py   出力: analysis/out/maru_win.txt
"""
import glob, re
from pathlib import Path
import numpy as np, pandas as pd
A = Path(__file__).parent; D = A.parent / "data"
K = ["競馬場", "競走年月日", "レース番号"]

def results():
    fs = ["2026_horselist_1-8月まとめ.csv"] + [f"2026{m:02d}_horselist.csv" for m in range(9, 13)] + ["202701_horselist.csv"]
    h = pd.concat([pd.read_csv(D / f, encoding="utf-8-sig", low_memory=False, usecols=K + ["馬番", "着順", "人気"]) for f in fs if (D / f).exists()])
    for c in ["着順", "人気", "馬番"]: h[c] = pd.to_numeric(h[c], errors="coerce")
    h = h.drop_duplicates(K + ["馬番"]).dropna(subset=["着順"])
    fs = ["pay2026.csv"] + [f"2026{m:02d}_payback.csv" for m in range(9, 13)] + ["202701_payback.csv"]
    p = pd.concat([pd.read_csv(D / f, encoding="utf-8-sig", low_memory=False, usecols=K + ["単勝組番", "単勝払戻金（円）"]) for f in fs if (D / f).exists()]).drop_duplicates(K)
    return h, p

def preds():
    out = []
    for f in sorted(glob.glob(str(A / "out/pred2_20*_*.csv"))):
        if "valid" in f or "underrated" in f: continue
        m = re.search(r"pred2_(\d{8})_(.+)\.csv", f); date, c = int(m.group(1)), m.group(2)
        if c == "帯広ば": continue
        x = pd.read_csv(f, encoding="utf-8-sig"); x["競馬場"], x["競走年月日"] = c, date
        out.append(x.rename(columns={"レース": "レース番号"}))
    return pd.concat(out, ignore_index=True)

def main():
    h, pay = results(); p = preds()
    p = p.merge(h, on=K + ["馬番"], how="inner")
    p["頭数"] = p.groupby(K)["馬番"].transform("size")
    p["wp"] = pd.to_numeric(p["勝率%"], errors="coerce")
    g = p[p["印"].isin(["◎", "○"])].pivot_table(index=K, columns="印", values=["wp", "着順", "人気", "馬番", "指数順", "位置取り"], aggfunc="first")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.dropna(subset=["着順_◎", "着順_○"]).reset_index()
    info = p.groupby(K).agg(頭数=("頭数", "first"), 距離=("距離", "first"), 荒れ=("荒れ判定", "first")).reset_index()
    tp = p[p["印"] == "○"][K + ["クラス変化", "前走", "注記", "近4走平均着順"]]
    tn = p[p["印"] == "◎"][K + ["クラス変化", "注記"]].rename(columns={"クラス変化": "クラス変化◎", "注記": "注記◎"})
    g = g.merge(info, on=K).merge(tp, on=K, how="left").merge(tn, on=K, how="left").merge(pay, on=K, how="left")
    g["荒れ"] = g["荒れ"].astype(str).str.extract(r"【(.)】")[0].fillna("不明")
    g["結果"] = np.select([g["着順_◎"] == 1, g["着順_○"] == 1], ["◎勝ち", "○勝ち"], "他")
    g["○単勝"] = np.where(g["着順_○"] == 1, pd.to_numeric(g["単勝払戻金（円）"], errors="coerce"), 0)
    g["差"] = g["wp_◎"] - g["wp_○"]
    g["比"] = g["wp_○"] / g["wp_◎"]
    g["○が人気上"] = g["人気_○"] < g["人気_◎"]
    g["○の前走着順"] = pd.to_numeric(g["前走"].astype(str).str.extract(r"^(\d+)着")[0], errors="coerce")
    L = []
    def tab(col, title):
        t = g.groupby(col, observed=True).agg(**{"R": ("結果", "size"), "○勝率%": ("結果", lambda s: (s == "○勝ち").mean() * 100),
              "◎勝率%": ("結果", lambda s: (s == "◎勝ち").mean() * 100), "○単勝回収率%": ("○単勝", "mean")})
        L.append(f"\n■ {title}\n" + t.round(1).to_string())
    L.append(f"対象: {g['競走年月日'].min()}〜{g['競走年月日'].max()} の前日予想 {len(g)}レース（帯広を除く）")
    L.append(f"◎の勝率 {(g['結果']=='◎勝ち').mean()*100:.1f}% / ○の勝率 {(g['結果']=='○勝ち').mean()*100:.1f}% / ○の単勝回収率 {g['○単勝'].mean():.0f}%")
    g["勝率差帯"] = pd.cut(g["差"], [-99, 0, 5, 10, 20, 99], labels=["○≧◎", "差0〜5", "差5〜10", "差10〜20", "差20以上"])
    tab("勝率差帯", "モデル勝率の差（◎−○）")
    g["確定人気"] = np.where(g["○が人気上"], "○が◎より人気", "◎が○より人気")
    tab("確定人気", "確定の人気はどちらが上か")
    g["○人気帯"] = pd.cut(g["人気_○"], [0, 1, 2, 3, 5, 99], labels=["1番人気", "2番人気", "3番人気", "4〜5番人気", "6番人気〜"])
    tab("○人気帯", "○の確定人気")
    g["◎人気帯"] = pd.cut(g["人気_◎"], [0, 1, 2, 3, 99], labels=["1番人気", "2番人気", "3番人気", "4番人気〜"])
    tab("◎人気帯", "◎の確定人気")
    tab("荒れ", "荒れ判定")
    g["○指数順"] = pd.cut(pd.to_numeric(g["指数順_○"], errors="coerce"), [0, 1, 2, 3, 99], labels=["1位", "2位", "3位", "4位〜"])
    tab("○指数順", "○の走破タイム指数順位")
    g["位置差"] = pd.cut(pd.to_numeric(g["位置取り_○"], errors="coerce") - pd.to_numeric(g["位置取り_◎"], errors="coerce"), [-9, -0.15, 0.15, 9], labels=["○が前", "ほぼ同じ", "○が後ろ"])
    tab("位置差", "位置取り（○と◎の比較）")
    g["○クラス"] = g["クラス変化"].fillna("不明").astype(str).str.replace(r"\(.*", "", regex=True)
    tab("○クラス", "○のクラス変化")
    g["◎転入"] = np.where(g["注記◎"].astype(str).str.contains("転入"), "◎が中央からの転入", "それ以外")
    tab("◎転入", "◎が中央からの転入馬か")
    g["○前走"] = pd.cut(g["○の前走着順"], [0, 1, 3, 5, 99], labels=["1着", "2〜3着", "4〜5着", "6着〜"])
    tab("○前走", "○の前走着順")
    g["頭数帯"] = pd.cut(g["頭数"], [0, 9, 11, 99], labels=["〜9頭", "10〜11頭", "12頭〜"])
    tab("頭数帯", "頭数")
    tab("競馬場", "競馬場")
    # 組み合わせ: 差が小さい & ○が人気上
    g["組合せ"] = np.where(g["差"] < 10, "差10未満", "差10以上") + "・" + g["確定人気"]
    tab("組合せ", "勝率差 × 確定人気")
    txt = "\n".join(L); print(txt)
    (A / "out/maru_win.txt").write_text(txt, encoding="utf-8")
    g.to_csv(A / "out/maru_win_races.csv", index=False, encoding="utf-8-sig")

if __name__ == "__main__":
    main()

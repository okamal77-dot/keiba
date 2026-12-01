"""能力モデルの ◎・○・▲ が3頭とも4着以内に来る (上位4頭に入る) のはどんなレースか.

使い方: python3 analysis/mark_top4.py
データ: predict_v2.py の検証行 analysis/out/pred2_underrated_rows_<競馬場>.csv (学習に使っていない直近3か月の予想. 2026年7〜11月).
  ◎・○・▲ = モデルの勝率順 1・2・3 (predict_v2.py の印と同じ).
レースの特徴: 競馬場, 頭数, 馬場, 距離, クラス, ◎○▲の実際の人気 (人気上位3頭との一致数, ◎が1番人気か),
  ◎の勝率 (モデル), ◎と○の勝率の差, 確定オッズの形・1番人気のオッズ・10倍以下の頭数 (確定オッズのある日だけ).
比べるもの: 「人気1〜3番が3頭とも4着以内」の率 (同じレース).
出力: analysis/out/mark_top4.csv, mark_top4_races.csv
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import odds_bets as OB
from race_profile import race_class

ROOT = Path(__file__).parent
DATA = ROOT.parent / "data"
KEY = ["競馬場", "競走年月日", "レース番号"]


def main():
    v = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted(glob.glob(str(ROOT / "out" / "pred2_underrated_rows_*.csv")))])
    v = v.drop_duplicates(KEY + ["馬番"], keep="last")
    v = v[v["着順"].notna() & v["勝率順"].notna()]
    rf = [DATA / "race2026.csv"] + [DATA / f"2026{m:02d}_racelist.csv" for m in (9, 10, 11)]
    rl = pd.concat([pd.read_csv(f, encoding="utf-8-sig", low_memory=False, usecols=KEY + ["レース名", "馬場", "距離"]) for f in rf if f.exists()])
    rl = rl.drop_duplicates(KEY, keep="last").set_index(KEY)
    fs = sorted((DATA / "odds").glob("2026*_odds.csv"), key=lambda f: "final" in f.name)
    od = pd.concat([pd.read_csv(f, encoding="utf-8-sig", low_memory=False, usecols=KEY + ["賭式", "番号1", "オッズ"]).query("賭式 == '単勝'")
                    for f in fs]).drop_duplicates(KEY + ["番号1"], keep="last")
    od["o"] = pd.to_numeric(od["オッズ"], errors="coerce")
    od = od[od["o"] > 0]
    oddmap = {k: g.sort_values(["o", "番号1"])["o"].tolist() for k, g in od.groupby(KEY)}
    rows = []
    for k, g in v.groupby(KEY):
        if len(g) < 5:
            continue
        g = g.sort_values("勝率順")
        mk = g.head(3)
        pop = g.sort_values(["人気", "馬番"]).head(3)
        oo = oddmap.get(k)
        name = rl["レース名"].get(k) if k in rl.index else None
        w = g["勝率"].tolist()
        rows.append({
            "競馬場": k[0], "競走年月日": k[1], "レース番号": k[2], "頭数": len(g),
            "◎○▲が4着以内の数": int((mk["着順"] <= 4).sum()), "◎○▲全部4着以内": bool((mk["着順"] <= 4).all()),
            "◎○▲全部3着以内": bool((mk["着順"] <= 3).all()),
            "人気1〜3が全部4着以内": bool((pop["着順"] <= 4).all()),
            "◎の人気": int(mk["人気"].iloc[0]), "◎○▲の人気の合計": int(mk["人気"].sum()),
            "人気上位3頭との一致数": int(len(set(mk["馬番"]) & set(pop["馬番"]))),
            "◎の勝率": w[0], "◎と○の差": w[0] - w[1], "▲と4番手の差": w[2] - w[3] if len(w) > 3 else np.nan,
            "上位3頭の勝率合計": sum(w[:3]),
            "馬場": str(rl["馬場"].get(k)).strip() if k in rl.index else None,
            "距離": pd.to_numeric(rl["距離"].get(k), errors="coerce") if k in rl.index else np.nan,
            "クラス": race_class(name) if isinstance(name, str) else None,
            "形": OB.shape_of(oo)[0] if oo and len(oo) >= 5 else None,
            "1番人気オッズ": oo[0] if oo else np.nan,
            "10倍以下": int(sum(x <= 10 for x in oo)) if oo else np.nan,
        })
    d = pd.DataFrame(rows)
    d["期"] = np.where(d["競走年月日"] < 20261001, "前半(7〜9月)", "後半(10〜11月)")
    bands = {
        "競馬場": None, "馬場": None, "クラス": None, "形": None,
        "頭数": [0, 8, 10, 12, 20],
        "距離": [0, 1000, 1400, 1600, 1800, 9999],
        "◎の人気": [0, 1, 2, 3, 99],
        "人気上位3頭との一致数": None,
        "◎○▲の人気の合計": [0, 6, 8, 10, 99],
        "◎の勝率": [0, 0.2, 0.3, 0.4, 0.5, 1],
        "◎と○の差": [-1, 0.05, 0.1, 0.2, 0.3, 1],
        "▲と4番手の差": [-1, 0.02, 0.05, 0.1, 1],
        "上位3頭の勝率合計": [0, 0.5, 0.6, 0.7, 0.8, 1.01],
        "1番人気オッズ": [0, 1.5, 2.0, 2.5, 3.0, 99],
        "10倍以下": [0, 2, 3, 4, 99],
    }

    def summ(x):
        r = {"レース": len(x), "◎○▲全部4着以内%": x["◎○▲全部4着以内"].mean() * 100,
             "◎○▲全部3着以内%": x["◎○▲全部3着以内"].mean() * 100,
             "4着以内の平均数": x["◎○▲が4着以内の数"].mean(),
             "参考 人気1〜3が全部4着以内%": x["人気1〜3が全部4着以内"].mean() * 100}
        for p, gp in x.groupby("期"):
            r[f"全部4着以内%({p})"] = gp["◎○▲全部4着以内"].mean() * 100
        return r

    out = [{"特徴": "全体", "値": "全体", **summ(d)}]
    for col, b in bands.items():
        key = d[col] if b is None else pd.cut(d[col], b)
        for val, g in d.groupby(key, observed=True):
            if len(g) >= 60:
                out.append({"特徴": col, "値": str(val), **summ(g)})
    t = pd.DataFrame(out)
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 20)
    print("対象:", len(d), "レース", d["競走年月日"].min(), "〜", d["競走年月日"].max())
    print(t.round(1).to_string(index=False))
    t.round(2).to_csv(ROOT / "out" / "mark_top4.csv", index=False, encoding="utf-8-sig")
    d.to_csv(ROOT / "out" / "mark_top4_races.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()

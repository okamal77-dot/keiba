"""券種ごとの買い方 (確定人気で組む) の 的中率・回収率 を比べ, 的中率の高い買い方を選ぶ.

使い方: python3 analysis/bet_menu.py
対象: 2022年1月〜2026年11月, ばんえいを除く, 5頭以上 (month_bets.py の読み込みと払戻の照合を使う).
(1) 全期間の 的中率・回収率 (90%区間)・平均点数 と 年ごとの回収率の幅.
(2) 確定オッズのある 2026年3月・6〜11月で, 1番人気のオッズ帯・オッズの形ごとの 的中率・回収率 (的中率の高い買い方だけ).
人気は確定人気 (同じ人気は馬番の小さい方を先). P=人気の順位.
出力: analysis/out/bet_menu.csv, bet_menu_cond.csv
"""
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

sys.argv = [sys.argv[0], str(Path(__file__).parent.parent / "data")]
import month_bets as MB  # noqa: E402
import odds_bets as OB  # noqa: E402

ROOT = Path(__file__).parent
DATA = ROOT.parent / "data"
KEY = MB.KEY
P = MB.P
MB.FILES = [(f"{y}_horselist_全月まとめ.csv", f"pay{y}.csv") for y in range(2022, 2026)] + [
    ("2026_horselist_1-8月まとめ.csv", "pay2026.csv"), ("202609_horselist.csv", "202609_payback.csv"),
    ("202610_horselist.csv", "202610_payback.csv"), ("202611_horselist.csv", "202611_payback.csv")]
MB.PLANS = {
    "単勝 1番人気": ("単勝", [P(1)]),
    "単勝 1,2番人気 (2点)": ("単勝", [P(1), P(2)]),
    "複勝 1番人気": ("複勝", [P(1)]),
    "複勝 2番人気": ("複勝", [P(2)]),
    "複勝 3番人気": ("複勝", [P(3)]),
    "ワイド 1-2": ("ワイド", [P(1, 2)]),
    "ワイド 1-3": ("ワイド", [P(1, 3)]),
    "ワイド 1軸→2,3 (2点)": ("ワイド", [P(1, 2), P(1, 3)]),
    "ワイド 1,2,3 BOX (3点)": ("ワイド", [P(a, b) for a, b in combinations([1, 2, 3], 2)]),
    "ワイド 1軸→2〜5 (4点)": ("ワイド", [P(1, x) for x in range(2, 6)]),
    "ワイド 1,2,3,4 BOX (6点)": ("ワイド", [P(a, b) for a, b in combinations([1, 2, 3, 4], 2)]),
    "馬連 1-2": ("馬連", [P(1, 2)]),
    "馬連 1軸→2,3 (2点)": ("馬連", [P(1, 2), P(1, 3)]),
    "馬連 1,2,3 BOX (3点)": ("馬連", [P(a, b) for a, b in combinations([1, 2, 3], 2)]),
    "馬連 1軸→2〜5 (4点)": ("馬連", [P(1, x) for x in range(2, 6)]),
    "馬連 1,2,3,4 BOX (6点)": ("馬連", [P(a, b) for a, b in combinations([1, 2, 3, 4], 2)]),
    "馬単 1→2": ("馬単", [P(1, 2)]),
    "馬単 1→2,3 (2点)": ("馬単", [P(1, 2), P(1, 3)]),
    "馬単 1→2〜5 (4点, 今のルール)": ("馬単", [P(1, x) for x in range(2, 6)]),
    "馬単 1,2 BOX (2点)": ("馬単", [P(1, 2), P(2, 1)]),
    "馬単 1,2,3 BOX (6点)": ("馬単", [P(a, b) for a, b in permutations([1, 2, 3], 2)]),
    "３連複 1-2-3": ("３連複", [P(1, 2, 3)]),
    "３連複 1-2軸→3〜6 (4点)": ("３連複", [P(1, 2, x) for x in range(3, 7)]),
    "３連複 1軸→2〜5 (6点)": ("３連複", [P(1, a, b) for a, b in combinations(range(2, 6), 2)]),
    "３連複 1,2,3,4 BOX (4点)": ("３連複", [P(*c) for c in combinations(range(1, 5), 3)]),
    "３連複 1軸→2〜6 (10点)": ("３連複", [P(1, a, b) for a, b in combinations(range(2, 7), 2)]),
    "３連複 1〜5 BOX (10点)": ("３連複", [P(*c) for c in combinations(range(1, 6), 3)]),
    "３連複 1軸→2,3→4〜8 (2頭目2,3 / 9点)": ("３連複", [P(1, 2, 3)] + [P(1, a, x) for a in (2, 3) for x in range(4, 9)][:8]),
    "３連単 1→2→3": ("３連単", [P(1, 2, 3)]),
    "３連単 1,2,3 BOX (6点)": ("３連単", [P(*c) for c in permutations([1, 2, 3], 3)]),
    "３連単 1→2,3,4→2,3,4 (6点, 今のルール)": ("３連単", [P(1, a, b) for a, b in permutations([2, 3, 4], 2)]),
    "３連単 1→2,3→2〜8 (12点)": ("３連単", [P(1, a, b) for a in (2, 3) for b in range(2, 9) if b != a]),
    "３連単 1→4,5,6→4,5,6 (6点)": ("３連単", [P(1, a, b) for a, b in permutations([4, 5, 6], 2)]),
    "３連単 1,2→1,2→3〜8 (12点)": ("３連単", [P(a, b, c) for a, b in [(1, 2), (2, 1)] for c in range(3, 9)]),
}
# 「1軸→2,3→4〜8」は 1-2-3 と 1-2-4..8, 1-3-4..8 (重複なし) にする
MB.PLANS["３連複 1軸→2,3→4〜8 (2頭目2,3 / 11点)"] = ("３連複", [P(1, 2, 3)] + [P(1, a, x) for a in (2, 3) for x in range(4, 9)])
del MB.PLANS["３連複 1軸→2,3→4〜8 (2頭目2,3 / 9点)"]


def main():
    h, p = MB.load()
    h = h[h["競走年月日"] >= 20220101]
    d = MB.races(h, p)
    names = list(MB.PLANS)
    rng = np.random.default_rng(0)
    y = d["競走年月日"] // 10000
    rows = []
    for n in names:
        lo, hi = MB.ci(d, n, rng)
        ry = [MB.roi(d[y == yy], n) for yy in sorted(y.unique())]
        rows.append({"券種": MB.PLANS[n][0], "買い方": n, "平均点数": d[n + "_点"].mean(),
                     "的中率%": (d[n + "_払"] > 0).mean() * 100, "回収率%": MB.roi(d, n), "90%区間": f"{lo:.0f}〜{hi:.0f}",
                     "年ごとの回収率": f"{min(ry):.0f}〜{max(ry):.0f}",
                     "当たり平均配当(円)": d.loc[d[n + "_払"] > 0, n + "_払"].mean()})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 260, "display.max_rows", 200, "display.max_colwidth", 45)
    print("対象:", len(d), "レース", d["競走年月日"].min(), "〜", d["競走年月日"].max())
    print(t.round(1).to_string(index=False))
    t.round(2).to_csv(ROOT / "out" / "bet_menu.csv", index=False, encoding="utf-8-sig")

    # (2) オッズ条件 (2026年の確定オッズ)
    fs = sorted((DATA / "odds").glob("2026*_odds.csv"), key=lambda f: "final" in f.name)
    od = pd.concat([pd.read_csv(f, encoding="utf-8-sig", low_memory=False, usecols=KEY + ["賭式", "番号1", "オッズ"]).query("賭式 == '単勝'")
                    for f in fs]).drop_duplicates(KEY + ["番号1"], keep="last")
    od["o"] = pd.to_numeric(od["オッズ"], errors="coerce")
    od = od[od["o"] > 0]
    feat = []
    for k, g in od.groupby(KEY):
        oo = sorted(g["o"].tolist())
        if len(oo) >= 5:
            feat.append({"競馬場": k[0], "競走年月日": k[1], "レース番号": k[2], "1番人気オッズ": oo[0], "形": OB.shape_of(oo)[0],
                         "2÷1": oo[1] / oo[0], "10倍以下": sum(o <= 10 for o in oo)})
    f = pd.DataFrame(feat)
    e = d.merge(f, on=KEY, how="inner")
    e["1番人気帯"] = pd.cut(e["1番人気オッズ"], [0, 1.3, 1.5, 2.0, 2.5, 99], labels=["〜1.3", "1.4〜1.5", "1.6〜2.0", "2.1〜2.5", "2.6〜"])
    e["10倍以下帯"] = e["10倍以下"].clip(upper=5).map({1: "1〜2", 2: "1〜2", 3: "3", 4: "4", 5: "5以上"})
    top = t.sort_values("的中率%", ascending=False)
    pick = [n for n in top["買い方"] if (t.set_index("買い方").loc[n, "回収率%"] >= 75)][:14]
    rows = []
    for col in ["1番人気帯", "形", "10倍以下帯"]:
        for v, g in e.groupby(col, observed=True):
            for n in pick:
                rows.append({"条件": col, "値": str(v), "買い方": n, "レース": len(g),
                             "的中率%": (g[n + "_払"] > 0).mean() * 100, "回収率%": MB.roi(g, n)})
    c = pd.DataFrame(rows)
    c.round(2).to_csv(ROOT / "out" / "bet_menu_cond.csv", index=False, encoding="utf-8-sig")
    print("\n== 2026年の確定オッズで条件別 (的中率の高い買い方, 回収率75%以上):", len(e), "レース")
    for col in ["1番人気帯", "形", "10倍以下帯"]:
        x = c[c["条件"] == col]
        print(f"\n-- {col}: 的中率%")
        print(x.pivot(index="買い方", columns="値", values="的中率%").round(0).to_string())
        print(f"-- {col}: 回収率%")
        print(x.pivot(index="買い方", columns="値", values="回収率%").round(0).to_string())


if __name__ == "__main__":
    main()

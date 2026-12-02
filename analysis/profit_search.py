"""回収率100%を超える券種・買い方・条件を探し, 別の期間で確かめる.

使い方: python3 analysis/profit_search.py
(1) 確定人気で組む33通りの買い方 (bet_menu.py と同じ) × レース条件 (競馬場, 頭数, クラス, 馬場, 距離, 月, と 競馬場×各条件).
    探す期間 2022〜2024年 で回収率100%以上 (200レース以上) のものを拾い, 確かめる期間 2025年〜2026年11月 で回収率を見る.
(2) 確定オッズのある 2026年3月・6〜11月: 1番人気のオッズ帯・オッズの形・10倍以下の頭数 (×競馬場) の条件で,
    前半 (3・6〜8月) で探し 後半 (9〜11月) で確かめる.
条件をたくさん試すと偶然100%を超えるものが必ず出るので, 確かめる期間でも100%を超えたものだけを「候補」とする.
出力: analysis/out/profit_search.csv, profit_search_odds.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bet_menu as BM  # noqa: F401  (MB.PLANS / MB.FILES を設定する)

MB = BM.MB
OB = BM.OB
from race_profile import race_class  # noqa: E402

ROOT = Path(__file__).parent
DATA = ROOT.parent / "data"
KEY = MB.KEY
RACE = [f"race{y}.csv" for y in (2022, 2023, 2024, 2025, 2026)] + ["202609_racelist.csv", "202610_racelist.csv", "202611_racelist.csv"]
MIN_N = 200


def roi(g, n):
    return g[n + "_払"].sum() / max(g[n + "_点"].sum() * 100, 1) * 100


def main():
    h, p = MB.load()
    h = h[h["競走年月日"] >= 20220101]
    d = MB.races(h, p)
    rl = pd.concat([pd.read_csv(DATA / f, encoding="utf-8-sig", low_memory=False, usecols=KEY + ["レース名", "馬場", "距離"])
                    for f in RACE if (DATA / f).exists()]).drop_duplicates(KEY, keep="last")
    d = d.merge(rl, on=KEY, how="left")
    d["クラス"] = [race_class(n) if isinstance(n, str) else None for n in d["レース名"]]
    d["馬場"] = d["馬場"].astype(str).str.strip()
    d["頭数帯"] = pd.cut(d["頭数"], [0, 8, 10, 12, 20], labels=["〜8頭", "9〜10頭", "11〜12頭", "13頭〜"]).astype(str)
    d["距離帯"] = pd.cut(pd.to_numeric(d["距離"], errors="coerce"), [0, 1000, 1400, 1600, 1800, 9999],
                       labels=["〜1000", "〜1400", "〜1600", "〜1800", "1801〜"]).astype(str)
    d["月"] = (d["競走年月日"] // 100 % 100).astype(str) + "月"
    d["期"] = np.where(d["競走年月日"] < 20250101, "探す", "確かめる")
    plans = list(MB.PLANS)
    conds = ["競馬場", "頭数帯", "クラス", "馬場", "距離帯", "月"]
    groups = []
    for c in conds:
        groups.append((c, d.groupby(c)))
    for c in conds[1:]:
        groups.append(("競馬場×" + c, d.groupby(["競馬場", c])))
    rows = []
    for name, gb in groups:
        for val, g in gb:
            a, b = g[g["期"] == "探す"], g[g["期"] == "確かめる"]
            if len(a) < MIN_N or len(b) < 100:
                continue
            for n in plans:
                ra = roi(a, n)
                if ra >= 100:
                    rows.append({"条件": name, "値": str(val), "買い方": n, "探すR": len(a), "探す回収率%": ra,
                                 "確かめるR": len(b), "確かめる回収率%": roi(b, n),
                                 "確かめる的中率%": (b[n + "_払"] > 0).mean() * 100})
    t = pd.DataFrame(rows)
    total_tests = sum(1 for name, gb in groups for val, g in gb if (g["期"] == "探す").sum() >= MIN_N and (g["期"] == "確かめる").sum() >= 100) * len(plans)
    pd.set_option("display.width", 260, "display.max_rows", 300, "display.max_colwidth", 40)
    print("対象:", len(d), "レース / 試した組み合わせ:", total_tests, "/ 探す期間で100%以上:", len(t))
    if len(t):
        t = t.sort_values("確かめる回収率%", ascending=False)
        print("確かめる期間でも100%以上:", int((t["確かめる回収率%"] >= 100).sum()), "/", len(t))
        print(t.head(40).round(1).to_string(index=False))
        print("\n確かめる期間の回収率 (探す期間で100%以上だったもの全体): 中央値", round(t["確かめる回収率%"].median(), 1))
    t.round(2).to_csv(ROOT / "out" / "profit_search.csv", index=False, encoding="utf-8-sig")

    # (2) オッズ条件 (2026年)
    fs = sorted((DATA / "odds").glob("2026*_odds.csv"), key=lambda f: "final" in f.name)
    od = pd.concat([pd.read_csv(f, encoding="utf-8-sig", low_memory=False, usecols=KEY + ["賭式", "番号1", "オッズ"]).query("賭式 == '単勝'")
                    for f in fs]).drop_duplicates(KEY + ["番号1"], keep="last")
    od["o"] = pd.to_numeric(od["オッズ"], errors="coerce")
    od = od[od["o"] > 0]
    feat = []
    for k, g in od.groupby(KEY):
        oo = sorted(g["o"].tolist())
        if len(oo) >= 5:
            feat.append({"競馬場": k[0], "競走年月日": k[1], "レース番号": k[2], "1番人気帯": pd.cut([oo[0]], [0, 1.3, 1.5, 2.0, 2.5, 3.0, 99]).astype(str)[0],
                         "形": OB.shape_of(oo)[0], "10倍以下": str(min(sum(o <= 10 for o in oo), 5))})
    e = d.merge(pd.DataFrame(feat), on=KEY, how="inner")
    e = e[e["競走年月日"] >= 20260301]
    e["期2"] = np.where(e["競走年月日"] < 20260901, "探す", "確かめる")
    rows = []
    oc = ["1番人気帯", "形", "10倍以下"]
    gl = [(c, e.groupby(c)) for c in oc] + [(f"{a}×{b}", e.groupby([a, b])) for i, a in enumerate(oc) for b in oc[i + 1:]] + \
        [("競馬場×" + c, e.groupby(["競馬場", c])) for c in oc]
    ntest = 0
    for name, gb in gl:
        for val, g in gb:
            a, b = g[g["期2"] == "探す"], g[g["期2"] == "確かめる"]
            if len(a) < 100 or len(b) < 60:
                continue
            ntest += len(plans)
            for n in plans:
                ra = roi(a, n)
                if ra >= 100:
                    rows.append({"条件": name, "値": str(val), "買い方": n, "探すR": len(a), "探す回収率%": ra,
                                 "確かめるR": len(b), "確かめる回収率%": roi(b, n), "確かめる的中率%": (b[n + "_払"] > 0).mean() * 100})
    u = pd.DataFrame(rows)
    print("\n== オッズ条件 (2026年):", len(e), "レース / 試した組み合わせ:", ntest, "/ 探す期間で100%以上:", len(u))
    if len(u):
        u = u.sort_values("確かめる回収率%", ascending=False)
        print("確かめる期間でも100%以上:", int((u["確かめる回収率%"] >= 100).sum()), "/", len(u))
        print(u.head(30).round(1).to_string(index=False))
        print("確かめる期間の回収率 中央値", round(u["確かめる回収率%"].median(), 1))
    u.round(2).to_csv(ROOT / "out" / "profit_search_odds.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()

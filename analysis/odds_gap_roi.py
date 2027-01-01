"""1・2・3番人気の単勝オッズの差と、買い方ごとの回収率の関係を調べる（2026年9月〜）。

オッズは data/odds の最終オッズ（月別 _01〜_03 と日別 final）を使う。
買い方と的中判定は fav_position.py と同じ（相手は人気順）。
使い方: python3 odds_gap_roi.py [競馬場]
"""
import glob
import sys

import numpy as np
import pandas as pd

COURSE = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = sys.argv[:1]  # fav_position は読み込み時に引数を見るので外しておく

import fav_position as F  # noqa: E402
import race_profile as RP  # noqa: E402
KEY = ["競馬場", "競走年月日", "レース番号"]


def fav_odds():
    fs = sorted(glob.glob("../data/odds/2026*_0?_odds.csv")) + sorted(glob.glob("../data/odds/*_final_odds.csv"))
    o = pd.concat([pd.read_csv(f, encoding="utf-8-sig", usecols=KEY + ["賭式", "番号1", "オッズ", "人気"]) for f in fs])
    o = o[o["賭式"] == "単勝"].dropna(subset=["オッズ"])
    o = o.drop_duplicates(KEY + ["番号1"], keep="last")
    o = o.sort_values(KEY + ["オッズ"])
    o["r"] = o.groupby(KEY).cumcount() + 1
    w = o[o["r"] <= 5].pivot_table(index=KEY, columns="r", values="オッズ")
    w.columns = [f"o{c}" for c in w.columns]
    return w.dropna(subset=["o1", "o2", "o3"])


def races():
    F.START, F.END, F.COURSE = 20260901, 20261231, COURSE
    hl, rl, pb, key = F.load()
    hl = hl[hl["着順"].notna() & hl["人気"].notna()]
    top = hl[hl["着順"].isin([1, 2, 3])].sort_values("着順")
    top = top.groupby(key).filter(lambda g: list(g["着順"]) == [1, 2, 3])
    order = top.groupby(key)["人気"].apply(lambda s: tuple(int(x) for x in s)).rename("順")
    fav = hl[hl["人気"] == 1].drop_duplicates(key).set_index(key)["着順"].rename("1人気着順")
    r = rl.set_index(key).join(order, how="inner").join(fav, how="inner")
    r = r.join(pb.set_index(key)[["３連単払戻金（円）", "３連複払戻金（円）", "馬単払戻金（円）"]], how="inner").dropna(
        subset=["３連単払戻金（円）", "３連複払戻金（円）", "馬単払戻金（円）"])
    r = r[r["頭数"] >= 7]
    r = r.join(fav_odds(), how="inner")
    r["判定"] = [(RP.profile(k[0], k[2], x["距離"], x["馬場"], x["頭数"], x["レース名"], x["競走種類名称"]) or (0, 0, None))[2]
                for k, x in r.iterrows()]
    return r


PICK = [
    "馬単 1人気 → 2-5人気 (4点)",
    "３連単 1人気1着 → 2-5人気 → 2-5人気 (12点)",
    "３連単 1人気2着 (2-5 → 1 → 2-5, 12点)",
    "３連単 1人気3着 (2-5 → 2-5 → 1, 12点)",
    "３連単 1人気外し 2-5人気BOX (24点)",
    "３連複 1人気軸 - 2-6人気 (10点)",
    "３連複 1人気外し 2-6人気BOX (10点)",
]
SHORT = ["馬単1着", "3単1着", "3単2着", "3単3着", "3単外し", "3複軸", "3複外し"]


def hit_pay(x, kind, pts):
    o = x["順"]
    if kind == "tri":
        return (o in pts), x["３連単払戻金（円）"]
    if kind == "trio":
        return (frozenset(o) in pts), x["３連複払戻金（円）"]
    return (o[:2] in pts), x["馬単払戻金（円）"]


def table(r, col, S):
    rows = []
    for b, g in r.groupby(col, observed=True):
        d = {col: b, "レース": len(g), "1人気勝率%": round((g["1人気着順"] == 1).mean() * 100, 1),
             "万馬券率%": round((g["３連単払戻金（円）"] >= 10000).mean() * 100, 1)}
        for nm, sh in zip(PICK, SHORT):
            kind, pts = S[nm]
            ret = sum(p for ok, p in (hit_pay(x, kind, set(pts)) for _, x in g.iterrows()) if ok)
            d[sh] = round(ret / (len(g) * len(pts) * 100) * 100, 0)
        rows.append(d)
    return pd.DataFrame(rows).set_index(col)


def main():
    r = races()
    S = F.strategies()
    r["1人気"] = pd.cut(r["o1"], [0, 1.5, 2.0, 3.0, 4.0, 99], labels=["〜1.5", "1.6〜2.0", "2.1〜3.0", "3.1〜4.0", "4.1〜"])
    r["2÷1"] = pd.cut(r["o2"] / r["o1"], [0, 1.5, 2.5, 4, 999], labels=["〜1.5倍", "1.5〜2.5倍", "2.5〜4倍", "4倍〜"])
    r["3÷2"] = pd.cut(r["o3"] / r["o2"], [0, 1.1, 1.3, 1.6, 999], labels=["〜1.1", "1.1〜1.3", "1.3〜1.6", "1.6〜"])
    r["10倍以下"] = pd.cut((r[["o1", "o2", "o3", "o4", "o5"]] <= 10).sum(axis=1), [0, 3, 4, 5], labels=["3頭以下", "4頭", "5頭"])
    pd.set_option("display.width", 250)
    print(f"{COURSE or '全場'} 2026/9〜12月 レース数 {len(r)}  荒れ判定 {r['判定'].value_counts().to_dict()}")
    print("列: 各買い方の回収率%（馬単1着=1人気→2-5, 3単1着/2着/3着=1人気を固定・相手2-5, 3単外し=2-5BOX, 3複軸=1人気-2-6, 3複外し=2-6BOX）\n")
    for col in ["1人気", "2÷1", "3÷2", "10倍以下"]:
        print(f"■ {col}（全レース）")
        print(table(r, col, S).to_string(), "\n")
    for vd in ["荒", "中"]:
        g = r[r["判定"] == vd]
        if len(g) < 100:
            continue
        for col in ["1人気", "2÷1"]:
            print(f"■ 荒れ判定「{vd}」× {col}")
            print(table(g, col, S).to_string(), "\n")
    # 相関: レースごとの指標と、各買い方の的中（0/1）・払戻の順位相関
    r["log21"] = np.log(r["o2"] / r["o1"])
    r["log32"] = np.log(r["o3"] / r["o2"])
    print("■ 順位相関（スピアマン）: 各買い方のレースごとの払戻（外れ=0）との相関")
    rows = []
    for nm, sh in zip(PICK, SHORT):
        kind, pts = S[nm]
        pay = np.array([p if ok else 0 for ok, p in (hit_pay(x, kind, set(pts)) for _, x in r.iterrows())])
        rows.append({"買い方": sh, **{c: round(float(np.corrcoef(pd.Series(pay).rank(), r[c].reset_index(drop=True).rank())[0, 1]), 3)
                                     for c in ["o1", "log21", "log32"]}})
    print(pd.DataFrame(rows).set_index("買い方").rename(columns={"o1": "1人気オッズ", "log21": "2÷1", "log32": "3÷2"}).to_string())


if __name__ == "__main__":
    main()

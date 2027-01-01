"""荒れ判定ごとに、1番人気を何着に置く（または外す）買い方が効率的かを調べる。

相手は人気順で選ぶ（2〜5番人気 など）。払戻は実際の配当、的中は着順の人気で判定する。
使い方: python3 fav_position.py [開始YYYYMMDD] [終了YYYYMMDD] [競馬場]
"""
import sys
from itertools import permutations, combinations

import pandas as pd

import race_profile as RP

D = "../data/"
START = int(sys.argv[1]) if len(sys.argv) > 1 else 20260101
END = int(sys.argv[2]) if len(sys.argv) > 2 else 20261231
COURSE = sys.argv[3] if len(sys.argv) > 3 else None


def rd(f):
    return pd.read_csv(D + f, encoding="utf-8-sig", low_memory=False)


def load():
    hl = pd.concat([rd("2026_horselist_1-8月まとめ.csv")] + [rd(f"2026{m:02d}_horselist.csv") for m in range(9, 13)])
    rl = pd.concat([rd("race2026.csv")] + [rd(f"2026{m:02d}_racelist.csv") for m in range(10, 13)])
    pb = pd.concat([rd("pay2026.csv")] + [rd(f"2026{m:02d}_payback.csv") for m in range(10, 13)])
    key = ["競馬場", "競走年月日", "レース番号"]
    f = lambda d: d[(d["競走年月日"] >= START) & (d["競走年月日"] <= END)
                    & ((d["競馬場"] == COURSE) if COURSE else True)].reset_index(drop=True)
    hl = f(hl.drop_duplicates(key + ["馬番"], keep="last"))
    rl = f(rl.drop_duplicates(key, keep="last"))
    pb = f(pb.drop_duplicates(key, keep="last"))
    return hl, rl, pb, key


# 買い方: 名前 → (券種, 点のリストを返す関数)。点は人気の並び（３連単は順序つき、３連複は集合、馬単は順序つき）
def strategies():
    S = {}
    A = [2, 3, 4, 5]
    S["３連単 1人気1着 → 2-5人気 → 2-5人気 (12点)"] = ("tri", [(1, a, b) for a, b in permutations(A, 2)])
    S["３連単 1人気2着 (2-5 → 1 → 2-5, 12点)"] = ("tri", [(a, 1, b) for a, b in permutations(A, 2)])
    S["３連単 1人気3着 (2-5 → 2-5 → 1, 12点)"] = ("tri", [(a, b, 1) for a, b in permutations(A, 2)])
    S["３連単 1人気2・3着 (24点)"] = ("tri", [(a, 1, b) for a, b in permutations(A, 2)] + [(a, b, 1) for a, b in permutations(A, 2)])
    S["３連単 1人気外し 2-5人気BOX (24点)"] = ("tri", list(permutations(A, 3)))
    S["３連単 1人気外し 2-6人気BOX (60点)"] = ("tri", list(permutations([2, 3, 4, 5, 6], 3)))
    B = [2, 3, 4, 5, 6]
    S["３連複 1人気軸 - 2-6人気 (10点)"] = ("trio", [frozenset((1, a, b)) for a, b in combinations(B, 2)])
    S["３連複 1人気外し 2-6人気BOX (10点)"] = ("trio", [frozenset(c) for c in combinations(B, 3)])
    S["３連複 1人気外し 2-7人気BOX (20点)"] = ("trio", [frozenset(c) for c in combinations([2, 3, 4, 5, 6, 7], 3)])
    S["馬単 1人気 → 2-5人気 (4点)"] = ("exa", [(1, a) for a in A])
    S["馬単 2-5人気 → 1人気 (4点)"] = ("exa", [(a, 1) for a in A])
    S["馬単 1人気外し 2-5人気BOX (12点)"] = ("exa", list(permutations(A, 2)))
    return S


def main():
    hl, rl, pb, key = load()
    hl = hl[hl["着順"].notna() & hl["人気"].notna()]
    top = hl[hl["着順"].isin([1, 2, 3])].sort_values("着順")
    top = top.groupby(key).filter(lambda g: list(g["着順"]) == [1, 2, 3])
    order = top.groupby(key)["人気"].apply(lambda s: tuple(int(x) for x in s)).rename("順")
    fav = hl[hl["人気"] == 1].drop_duplicates(key).set_index(key)["着順"].rename("1人気着順")
    r = rl.set_index(key).join(order, how="inner").join(fav, how="inner")
    r = r.join(pb.set_index(key)[["３連単払戻金（円）", "３連複払戻金（円）", "馬単払戻金（円）"]], how="inner")
    r = r.dropna(subset=["３連単払戻金（円）", "３連複払戻金（円）", "馬単払戻金（円）"])
    r = r[r["頭数"] >= 7]
    v = []
    for k, x in r.iterrows():
        p = RP.profile(k[0], k[2], x["距離"], x["馬場"], x["頭数"], x["レース名"], x["競走種類名称"])
        v.append(p[2] if p else None)
    r["判定"] = v
    r = r[r["判定"].notna()]
    print(f"{COURSE or '全場'} 期間 {START}〜{END}  レース数 {len(r)}  内訳 {r['判定'].value_counts().to_dict()}\n")

    print("■ 1番人気の着順（割合）")
    t = r.assign(着=r["1人気着順"].clip(upper=4).map({1: "1着", 2: "2着", 3: "3着", 4: "4着以下"}))
    print((pd.crosstab(t["判定"], t["着"], normalize="index") * 100).round(1).to_string())
    print()

    S = strategies()
    rows = []
    for name, (kind, pts) in S.items():
        n = len(pts)
        for vd, g in list(r.groupby("判定")) + [("全体", r)]:
            hit = ret = 0
            for _, x in g.iterrows():
                o = x["順"]
                if kind == "tri":
                    ok = o in pts
                    pay = x["３連単払戻金（円）"]
                elif kind == "trio":
                    ok = frozenset(o) in pts
                    pay = x["３連複払戻金（円）"]
                else:
                    ok = o[:2] in pts
                    pay = x["馬単払戻金（円）"]
                if ok:
                    hit += 1
                    ret += pay
            rows.append({"買い方": name, "判定": vd, "レース": len(g), "的中率%": round(hit / len(g) * 100, 1),
                         "回収率%": round(ret / (len(g) * n * 100) * 100, 1)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    for col in ["回収率%", "的中率%"]:
        print(f"■ {col}")
        print(out.pivot(index="買い方", columns="判定", values=col)[[c for c in ["荒", "中", "堅", "全体"] if c in set(out["判定"])]].reindex(list(S)).to_string())
        print()


if __name__ == "__main__":
    main()

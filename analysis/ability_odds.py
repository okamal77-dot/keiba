"""オッズ × 能力値（基準50からの＋／−）と成績・回収率の関係（2026年9〜12月, 学習に使っていない期間）。

能力値は ability_index.py と同じ作り方（近5走の6要素 → 偏差値, 平均50・標準偏差10）。
9月より前のデータだけで学習し, 9〜12月の確定単勝オッズと突き合わせる（ばんえい除く）。
  ＋／−  : 能力値が50以上か未満か（全馬の平均が基準）
  レース内: 能力値 − そのレースの出走馬の平均（メンバー内で上か下か）
使い方: python3 analysis/ability_odds.py data [競馬場]
出力: analysis/out/abo_*.csv
"""
import glob
import sys

import numpy as np
import pandas as pd

import ability_index as A
import predict_race as P
import trifecta_factors as T

KEY = T.KEY
COURSE = sys.argv[2] if len(sys.argv) > 2 else None  # sys.argv[1] は data ディレクトリ (trifecta_factors が読む)
CUT = pd.Timestamp("2026-08-31")


def ability():
    h, _, _ = T.load()
    h["予想対象"] = False
    h = T.features(h)
    h = h[h["競馬場"] != "帯広ば"]
    h = A.add_runs(h)
    h["人気c"] = h["人気"].clip(upper=10)
    h["頭数帯"] = pd.cut(h["頭数"], [0, 8, 10, 12, 99])
    jr = A.jockey_rates(h)
    d = h[h["年"] >= 2024].copy()
    f = A.features(d, jr)
    tr = d[d["日付"] <= CUT]
    X, M, O, _ = P.pad(tr, f.loc[tr.index])
    b, mu, sd = P.fit(X, M, O)
    score = ((f - mu) / sd) @ b
    s_mu, s_sd = score.loc[tr.index].mean(), score.loc[tr.index].std()
    d["能力値"] = 50 + 10 * (score - s_mu) / s_sd
    d = d[d["日付"] > CUT].copy()
    d["能力値順"] = d.groupby(KEY)["能力値"].rank(ascending=False, method="first")
    d["レース内差"] = d["能力値"] - d.groupby(KEY)["能力値"].transform("mean")
    return d


def odds():
    fs = sorted(glob.glob(str(T.DATA / "odds/2026*_0?_odds.csv"))) + sorted(glob.glob(str(T.DATA / "odds/2026*_final_odds.csv")))
    o = pd.concat([pd.read_csv(x, encoding="utf-8-sig", usecols=KEY + ["賭式", "番号1", "オッズ"]) for x in fs])
    o = o[o["賭式"] == "単勝"].dropna(subset=["オッズ"]).drop_duplicates(KEY + ["番号1"], keep="last")
    return o.rename(columns={"番号1": "馬番", "オッズ": "単勝オッズ"})[KEY + ["馬番", "単勝オッズ"]]


def summary(g):
    win = g["着順"] == 1
    return pd.Series({"頭数": len(g), "勝率%": win.mean() * 100, "3着内率%": g["top3"].mean() * 100,
                      "単勝回収率%": (win * g["単勝オッズ"]).mean() * 100})


def main():
    d = ability().merge(odds(), on=KEY + ["馬番"], how="inner")
    if COURSE:
        d = d[d["競馬場"] == COURSE]
    d["オッズ帯"] = pd.cut(d["単勝オッズ"], [0, 1.9, 2.9, 4.9, 9.9, 19.9, 49.9, 9999],
                       labels=["〜1.9", "2.0〜2.9", "3.0〜4.9", "5.0〜9.9", "10〜19.9", "20〜49.9", "50〜"])
    d["能力"] = np.where(d["能力値"] >= 50, "＋(50以上)", "−(50未満)")
    d["能力幅"] = pd.cut(d["能力値"] - 50, [-99, -10, -5, 0, 5, 10, 99],
                      labels=["−10以下", "−10〜−5", "−5〜0", "0〜+5", "+5〜+10", "+10以上"])
    d["レース内"] = np.where(d["レース内差"] >= 0, "メンバー平均以上", "平均未満")
    pd.set_option("display.width", 250)
    tag = COURSE or "全場"
    print(f"{tag} 2026/9〜12月 {d.groupby(KEY).ngroups}レース {len(d)}頭（能力値は8月までで学習）\n")

    print("■ 能力値の＋／−だけで分けた場合")
    t = d.groupby("能力").apply(summary)
    print(t.round(1).to_string(), "\n")

    print("■ 能力値の幅（50からの差）")
    t = d.groupby("能力幅", observed=True).apply(summary)
    print(t.round(1).to_string(), "\n")
    t.to_csv(str(T.OUT) + f"/abo_幅_{tag}.csv", encoding="utf-8-sig")

    for col, nm in [("能力", "＋／−"), ("レース内", "レース内の上下")]:
        print(f"■ オッズ帯 × 能力値{nm}")
        t = d.groupby(["オッズ帯", col], observed=True).apply(summary).unstack(col)
        cols = [c for c in ["頭数", "勝率%", "単勝回収率%", "3着内率%"]]
        print(t[cols].round(1).to_string(), "\n")
        t.to_csv(str(T.OUT) + f"/abo_オッズ帯x{nm}_{tag}.csv", encoding="utf-8-sig")

    # 1番人気に絞る: 能力値の＋／−, メンバー内の能力値順位
    fav = d.sort_values("単勝オッズ").groupby(KEY).head(1).copy()
    fav["能力値順位"] = pd.cut(fav["能力値順"], [0, 1, 2, 3, 99], labels=["1位", "2位", "3位", "4位以下"])
    print("■ 1番人気（最低オッズの馬）を能力値で分けた場合")
    for col in ["能力", "能力幅", "能力値順位"]:
        t = fav.groupby(col, observed=True).apply(summary)
        print(t.round(1).to_string(), "\n")
    print("■ 1番人気 × オッズ帯 × 能力値順位（1位かどうか）")
    fav["能力値1位"] = np.where(fav["能力値順"] == 1, "能力値1位", "2位以下")
    t = fav.groupby(["オッズ帯", "能力値1位"], observed=True).apply(summary).unstack("能力値1位")
    print(t[["頭数", "勝率%", "単勝回収率%"]].round(1).to_string(), "\n")
    t.to_csv(str(T.OUT) + f"/abo_1番人気_{tag}.csv", encoding="utf-8-sig")

    # 穴（10倍以上）で能力値がメンバー上位の馬
    lo = d[d["単勝オッズ"] >= 10].copy()
    lo["能力値順位"] = pd.cut(lo["能力値順"], [0, 3, 5, 99], labels=["1〜3位", "4〜5位", "6位以下"])
    print("■ 10倍以上の馬 × メンバー内の能力値順位")
    t = lo.groupby(["オッズ帯", "能力値順位"], observed=True).apply(summary).unstack("能力値順位")
    print(t[["頭数", "勝率%", "単勝回収率%", "3着内率%"]].round(1).to_string())
    t.to_csv(str(T.OUT) + f"/abo_穴_{tag}.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()

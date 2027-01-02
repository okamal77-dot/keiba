import pandas as pd,sys
C=sys.argv[1]; T=sys.argv[2]
s=pd.read_csv("odds_log/snapshots.csv",encoding="utf-8-sig"); s=s[(s["記録時刻"]==T)&(s["競馬場"]==C)&(s["競走年月日"]==20270102)]
p=pd.read_csv(f"out/pred2_20270102_{C}.csv",encoding="utf-8-sig")
a=pd.read_csv(f"out/ab_20270102_{C}.csv",encoding="utf-8-sig")[["レース番号","馬番","能力値","能力値順","近走数"]].rename(columns={"レース番号":"レース"})
hs=pd.read_csv("out/horse_style.csv",encoding="utf-8-sig")[["馬名","脚質"]]
m=p.merge(a,on=["レース","馬番"],how="left").merge(hs,on="馬名",how="left").merge(s[["レース番号","馬番","単勝オッズ","人気"]].rename(columns={"レース番号":"レース"}),on=["レース","馬番"],how="inner")
m["差"]=m["能力値"]-m.groupby("レース")["能力値"].transform("mean")
m["wp"]=m["補正勝率%"]; m["EV"]=m["wp"]/100*m["単勝オッズ"]
def fl(x):
    f=[];o=x.単勝オッズ
    if x.人気==1: f.append(f"1人気:能力{int(x.能力値順)}位"+("!" if x.能力値順>=4 else "")+("(地方実績なし)" if x.近走数==0 else ""))
    if 3<=o<5 and x.差<0: f.append("割引")
    if 10<=o<20 and x.能力値>=50: f.append("中穴◯")
    if o>=50 and x.能力値<50: f.append("消し")
    if x.EV>=1.2 and o<50: f.append(f"EV{x.EV:.2f}")
    return " ".join(f)
m["メモ"]=m.apply(fl,axis=1)
m.to_csv(f"/tmp/claude-0/s/496182750983/scratchpad/live_{C}.csv",index=False,encoding="utf-8-sig")
for r,g in m.groupby("レース"):
    if len(sys.argv)>3 and r not in map(int,sys.argv[3].split(",")): continue
    g=g.sort_values("単勝オッズ"); print(f"\n## {r}R {g.レース名.iloc[0]} {str(g.荒れ判定.dropna().iloc[0])[:14] if g.荒れ判定.notna().any() else ""}")
    for x in g.head(7).itertuples():
        print(f"{x.印 if x.印==x.印 else '  '} {x.馬番:2d} {x.馬名[:9]:<9} {int(x.人気):2d}人{x.単勝オッズ:6.1f} 勝{x.wp:5.1f}% EV{x.EV:4.2f} 能{x.能力値:5.1f}({int(x.能力値順)}) {x.脚質 if x.脚質==x.脚質 else '?'} {x.メモ}")
    rest=g.iloc[7:]; print("   他:",", ".join(f"{x.馬番}({x.単勝オッズ:.0f}倍{' '+x.メモ if x.メモ else ''})" for x in rest.itertuples()))

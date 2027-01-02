import pandas as pd, html, re, sys
A="/home/user/keiba/analysis/"; S="/tmp/claude-0/s/496182750983/scratchpad/"
T="2027-01-02 11:58 zip"; TL="1/2 11:58"
ob=open(S+"ob0102c.txt",encoding="utf-8").read()
blocks={}
for b in re.split(r"\n(?=\S+ \d+R  形)",ob):
    mm=re.match(r"(\S+) (\d+)R  形:(\S+)",b)
    if mm: blocks[(mm.group(1),int(mm.group(2)))]=b.strip().split("\n")
prev=pd.read_csv(A+"out/予想詳細_20270102_名古屋_レース別.csv",encoding="utf-8-sig").set_index("レース")
rl=pd.read_csv("/home/user/keiba/data/entries/20270102_racelist.csv",encoding="utf-8-sig")
NOTE={("名古屋",1):"5 エイシンビクーニャ（1.7倍・能力値1位）は1着固定の形。○6（4.3倍・期待値1.39）が2着の本線、▲1（13.4倍・期待値1.38）を押さえ。",
("名古屋",2):"◎5 ギリーカラムは1.2倍・勝率89%。2番人気7は勝率2%と弱く、2着は11・1を厚めに。③★。",
("名古屋",3):"1番人気11は能力値8位・モデル勝率9%。ルールは11軸。モデルは◎1（9.4倍・期待値3.24）と○9（14.4倍・期待値2.88）を推す。11頭で崩れた場合に備え1・9からの少額も一案。",
("名古屋",4):"前日から人気が入れ替わり、1番人気は5 デルファイア（3.2倍・能力値9位・割引の形）。ルールは見送り。買うなら◎4（4.1倍・期待値1.25）と○1（能力値1位）が軸、▲3 マーレオ（12.8倍・期待値2.37）を3着候補。",
("名古屋",5):"2強で見送り。1番人気7は中央からの転入で、モデルは評価できていない。◎5（3.7倍・期待値1.42）、○1（12.5倍・中穴で能力値＋・期待値2.44）。",
("名古屋",6):"2強。馬単7 → 8,3,5,4。▲9 ピクシーゲイル（能力値3位）が21.5倍まで下がり期待値4.34。3着候補に。",
("名古屋",7):"2強で見送り。1番人気7は中央からの転入（1.6倍）。◎3 ウメミライは2.9倍で勝率84%・期待値2.43。買うなら3の単勝か、3と7の2頭軸。",
("名古屋",8):"1強（2.8倍）だが1番人気5は能力値6位で、検証では勝ちにくい形。○8 ラブミーアゲイン（14.4倍・能力値1位・期待値2.55）と4 ディアマント（11.4倍）が中穴で能力値＋。ルールの３連単は割引して少額に。",
("名古屋",9):"ルールは12 → 2,1 → 2,1。◎2（6.3倍・期待値2.60）と○1（9.4倍・期待値3.92）が相手に入り、モデルとも合う。",
("名古屋",10):"◎1 ペプチドプラタ（1.3倍・能力値74.7）は1着固定。2番人気10は勝率1%と弱い。穴は6 ベラケンタウロス（24倍・期待値4.25・能力値2位）。",
("名古屋",11):"6と10が3.3倍で並ぶ4強。ルールの馬単は6軸だが、能力値1位は◎10 ザンテソーロ。締切で10が1番人気になれば10が軸。7 アレステソーロ（33倍・能力値2位・期待値4.74）が穴。",
("名古屋",12):"ルールは3 → 10,4 → 10,4。1番人気3は能力値1位だがモデル勝率は9%。8 チョコブラウニー（12倍・中穴で能力値＋）が穴。荒れ判定なので少額に。",
("川崎",11):"3強で３連単は見送り、馬単3 → 6,2,8,5。1番人気3 オメガギネスは地方の実績がなくモデルは評価できない。◎2 アランバローズ（4.4倍・能力値1位・期待値1.12）、▲9 ジョージテソーロ（17倍・期待値2.12・中穴で能力値＋）。"}
e=lambda s:"" if s is None or (isinstance(s,float) and pd.isna(s)) else html.escape(str(s))
def t(x): x=int(x); return f"{x//100}:{x%100:02d}"
def data(C):
    s=pd.read_csv(A+"odds_log/snapshots.csv",encoding="utf-8-sig"); s=s[(s["記録時刻"]==T)&(s["競馬場"]==C)&(s["競走年月日"]==20270102)]
    p=pd.read_csv(A+f"out/pred2_20270102_{C}.csv",encoding="utf-8-sig")
    a=pd.read_csv(A+f"out/ab_20270102_{C}.csv",encoding="utf-8-sig")[["レース番号","馬番","能力値","能力値順","近走数"]].rename(columns={"レース番号":"レース"})
    hs=pd.read_csv(A+"out/horse_style.csv",encoding="utf-8-sig")[["馬名","脚質"]].drop_duplicates("馬名")
    m=p.merge(a,on=["レース","馬番"],how="left").merge(hs,on="馬名",how="left").merge(s[["レース番号","馬番","単勝オッズ","人気"]].rename(columns={"レース番号":"レース"}),on=["レース","馬番"],how="inner")
    m["差"]=m["能力値"]-m.groupby("レース")["能力値"].transform("mean")
    m["wp"]=m["補正勝率%"]; m["t3"]=m["3着内率%"]; m["EV"]=m["wp"]/100*m["単勝オッズ"]
    return m
def memo(x):
    f=[];o=x.単勝オッズ
    if x.人気==1: f.append(f"1番人気・能力値{int(x.能力値順)}位"+("（勝ちにくい形）" if x.能力値順>=4 else "")+("・地方実績なし" if x.近走数==0 else ""))
    if 3<=o<5 and x.差<0: f.append("割引（3〜5倍で平均未満）")
    if 10<=o<20 and x.能力値>=50: f.append("中穴で能力値＋")
    if o>=50 and x.能力値<50: f.append("消し")
    return " / ".join(f)
css=open(S+"pdf2/style.css").read()
P=[f"<html><head><meta charset='utf-8'><link href='https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;700&display=block' rel='stylesheet'><style>{css}</style></head><body>"]
P.append(f"<h1>2027年1月2日（土）名古屋 全レース＋川崎11R 予想</h1><div class='sub'>オッズ: {TL}時点（締切前のため変わります）／前日予想: 1/1 23時台（想定オッズ）／取消・除外: 名古屋2R 4 ストレンジャー（当日）、7R 11 メイショウハネウマ</div>")
P.append("<div class='note'><b>見方</b>　<b>今日のルール判定</b>＝現在オッズでの odds_bets（形・３連単・馬単・1,000円配分・③）。<b>前日</b>＝前夜に出した印・想定人気・想定オッズ・コメント。期待値＝補正勝率×現在の単勝オッズ（1.0超が妙味）。能力値＝偏差値（50が全馬平均）。<br>"
 "<b>使った傾向（名古屋 2026年9〜12月）</b>：①1番人気は1着固定（馬単1→2〜5番人気 85〜88%）②1番人気の能力値が4位以下なら勝率33%（1位なら52%）③3〜5倍で能力値がメンバー平均未満は割引 ④10〜20倍は能力値＋を選ぶ ⑤50倍以上で能力値−は消し。<br>"
 "<b>注意</b>：中央からの転入馬は地方の実績がなく、モデル・能力値は低く出ます（5R・7Rの1番人気など）。</div>")
races=[("名古屋",r) for r in range(1,13)]+[("川崎",11)]
D={C:data(C) for C in ["名古屋","川崎"]}
P.append("<h2>レース一覧（現在オッズ）</h2><table class='sum'><tr><th>場</th><th>R</th><th>発走</th><th>レース名</th><th>荒れ</th><th>形</th><th>1番人気</th><th>モデル◎</th><th>今日のルール</th><th>前日の◎</th></tr>")
for C,r in races:
    g=D[C][D[C]["レース"]==r].sort_values("単勝オッズ"); f=g.iloc[0]; d=g[g["印"]=="◎"].iloc[0]; b=blocks[(C,r)]
    ar=str(g["荒れ判定"].dropna().iloc[0]); av=re.search(r"【(.)】",ar).group(1)
    st=rl[(rl["競馬場"]==C)&(rl["レース番号"]==r)].iloc[0]
    rule=[]; 
    for ln in b[1:3]:
        k,v=ln.strip().split(":",1); v=v.strip()
        rule.append(k.strip().replace("３連単","3単")+" "+("見送り" if v.startswith("見送り") else v.split(" (")[0].replace(" ","")))
    pv=f"{prev.loc[r,'◎']}" if C=="名古屋" else "—"
    P.append(f"<tr><td>{C}</td><td class='n'><b>{r}</b></td><td>{t(st.発走時刻)}</td><td>{e(st.レース名)[:11]}</td><td><span class='tag {av}'>{av}</span></td><td>{b[0].split('形:')[1].split()[0]}</td>"
             f"<td>{f.馬番} {e(f.馬名)}<br><span class='pv'>{f.単勝オッズ:.1f}倍・能力値{int(f.能力値順)}位</span></td><td>{d.馬番} {e(d.馬名)}<br><span class='pv'>{d.単勝オッズ:.1f}倍・期待値{d.EV:.2f}</span></td><td>{'<br>'.join(e(x) for x in rule)}</td><td>{e(pv)}</td></tr>")
P.append("</table><div style='page-break-after:always'></div>")
for C,r in races:
    g=D[C][D[C]["レース"]==r].sort_values("単勝オッズ"); b=blocks[(C,r)]
    st=rl[(rl["競馬場"]==C)&(rl["レース番号"]==r)].iloc[0]
    ar=str(g["荒れ判定"].dropna().iloc[0]); mm=re.search(r"【(.)】推定万馬券率(\d+)%・上位4人気決着(\d+)%",ar)
    P.append(f"<div class='race'><div class='rh'><span><b>{C} {r}R {e(st.レース名)}</b>　{int(st.距離)}m・{len(g)}頭・発走 {t(st.発走時刻)}</span><span><span class='tag {mm.group(1)}'>荒れ判定 {mm.group(1)}</span> 万馬券率{mm.group(2)}%・上位4人気決着{mm.group(3)}%</span></div>")
    rows="".join(f"<div><b>{e(ln.split(':',1)[0].strip())}</b>：{e(ln.split(':',1)[1].strip())}</div>" for ln in b[1:] if ":" in ln)
    P.append(f"<div class='two'><div class='today'><div class='lab'>今日のルール判定（{TL}）　形: {e(b[0].split('形:')[1].split()[0])}　オッズ(1〜5番人気): {e(b[0].split('オッズ(1〜5番人気):')[1].strip())}</div>{rows}<div class='cur'><b>現時点の見立て：</b>{e(NOTE[(C,r)])}</div></div>")
    if C=="名古屋":
        pr=prev.loc[r]
        P.append(f"<div class='prev'><div class='lab'>前日の予想（1/1夜）</div><div><b>◎</b> {e(pr['◎'])}（勝率{pr['◎勝率%']:.0f}%）</div><div><b>想定1番人気</b> {e(pr['想定1番人気'])}（能力値{pr['1番人気の能力値順位']}位）</div><div><b>馬単</b> {e(pr['馬単(1番人気→想定2〜5番人気)'])}</div><div><b>モデル</b> {e(pr['モデルの買い目'])}</div><div><b>コメント</b> {e(pr['コメント'])}</div></div></div>")
    else:
        P.append(f"<div class='prev'><div class='lab'>前日の予想（1/1夜）</div><div><b>◎</b> 2 アランバローズ</div><div><b>モデル</b> {e(g['買い目'].dropna().iloc[0])}</div><div><b>朝の前売り</b> 3 2.1倍／6 2.6倍／2 7.0倍 → 3強で３連単 3→6,2,11→6,2,11</div></div></div>")
    P.append("<table><tr><th>印</th><th>馬番</th><th>馬名</th><th>騎手</th><th>脚質</th><th>人気</th><th>単勝</th><th>前日想定<br>人気/オッズ</th><th>勝率<br>(補正)</th><th>3着内</th><th>期待値</th><th>能力値</th><th>順</th><th>平均差</th><th>前走</th><th>傾向メモ</th></tr>")
    for h in g.itertuples():
        m=memo(h); cls=("kesi" if "消し" in m else "ana" if "中穴" in m else "wari" if ("割引" in m or "勝ちにくい" in m) else "")
        ev=f"<b class='hi'>{h.EV:.2f}</b>" if h.EV>=1.2 and h.単勝オッズ<50 else f"{h.EV:.2f}"
        P.append(f"<tr class='{cls}'><td class='mk'>{e(h.印)}</td><td class='n'><b>{h.馬番}</b></td><td>{e(h.馬名)}</td><td>{e(h.騎手)}</td><td>{e(h.脚質)}</td>"
                 f"<td class='n'>{int(h.人気)}</td><td class='n'><b>{h.単勝オッズ:.1f}</b></td><td class='n pv'>{int(h.想定人気)}人 / {h.補正オッズ:.1f}</td>"
                 f"<td class='n'><span class='bar' style='width:{min(h.wp,90)*0.35:.0f}px'></span>{h.wp:.1f}%</td><td class='n'>{h.t3:.0f}%</td><td class='n'>{ev}</td>"
                 f"<td class='n'>{h.能力値:.1f}</td><td class='n'>{int(h.能力値順)}</td><td class='n'>{h.差:+.1f}</td><td>{e(h.前走)}</td><td class='memo'>{m}</td></tr>")
    P.append("</table></div>")
P.append("</body></html>")
open(sys.argv[1]+".html","w").write("".join(P))

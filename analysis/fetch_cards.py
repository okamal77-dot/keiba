"""keiba.go.jp の出馬表（DebaTable）から、predict_v2.py 用の出走表を作る。

使い方:
  python3 fetch_cards.py YYYYMMDD [保存先ディレクトリ]
  → ../data/entries/YYYYMMDD_horselist.csv と _racelist.csv を書く
  --html DIR を付けると、取得済みの HTML（rl_<場>.html, d_<場>_<R>.html）を使う。
"""
import html as H
import os
import re
import sys
import time
import urllib.request

import pandas as pd

BABA = {"3": "帯広ば", "10": "盛岡", "11": "水沢", "18": "浦和", "19": "船橋", "20": "大井",
        "21": "川崎", "22": "金沢", "23": "笠松", "24": "名古屋", "27": "園田", "28": "姫路",
        "31": "高知", "32": "佐賀", "36": "門別"}
BASE = "https://www.keiba.go.jp/KeibaWeb/TodayRaceInfo/"
UA = {"User-Agent": "Mozilla/5.0"}


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return open(path, encoding="utf-8").read()
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        t = r.read().decode("utf-8", "ignore")
    open(path, "w", encoding="utf-8").write(t)
    time.sleep(1)
    return t


def text(s):
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"[ \t\r\n\xa0]+", " ", H.unescape(s)).strip(" ")


def tokens(s):
    s = re.sub(r"<(td|th|span|br|p|div|li)[^>]*>", "|", s)
    s = H.unescape(re.sub(r"<[^>]+>", "", s)).replace("\xa0", " ")
    return [re.sub(r"\s+", " ", x).strip() for x in s.split("|") if x.strip()]


def z2h(s):
    return s.translate(str.maketrans("０１２３４５６７８９ｍ", "0123456789m"))


def parse_card(t, jo, date, rno, grade):
    h4 = text(re.search(r"<h4>(.*?)</h4>", t, re.S).group(1))
    m = re.search(r"(\d{1,2}):(\d\d)発走", h4)
    start = int(m.group(1)) * 100 + int(m.group(2)) if m else None
    title = text(re.search(r'<section class="raceTitle">.*?<h3>(.*?)</h3>', t, re.S).group(1))
    li = [text(x) for x in re.findall(r'<ul class="dataArea">(.*?)</ul>', t, re.S)[0].split("<li>")[1:]]
    info = li[0]
    md = re.search(r"(ダート|芝)\s*(\d+)m（(.)", z2h(info))
    tenki = re.search(r"天候：(\S+)", info)
    baba = re.search(r"馬場：(\S+)", info)
    cond = re.search(r"(サラブレッド系.*?)\s*＊", info)
    prize = [int(x.replace(",", "")) for x in re.findall(r"着([\d,]+)円", " ".join(li[1:]))] + [None] * 5
    blocks = t.split('<tr class="tBorder">')[1:]
    rows = []
    waku = None
    for b in blocks:
        b = b.split("</tbody>\n                </table>\n            </section>")[0]
        mw = re.search(r'class="courseNum course_\d+">\s*(\d+)', b)
        if mw:
            waku = int(mw.group(1))
        umaban = int(re.search(r'class="horseNum">\s*(\d+)', b).group(1))
        name = text(re.search(r'class="horseName"[^>]*>(.*?)</a>', b, re.S).group(1))
        jm = re.search(r'class="jockeyName"[^>]*>(.*?)<span class="jockeyarea">（(.*?)）', b, re.S)
        jockey, jarea = text(jm.group(1)), jm.group(2)
        tr = re.search(r"TrainerMark[^>]*>(.*?)</a>", b, re.S)
        tm = re.match(r"(.*?)（(.*?)）", text(tr.group(1)))
        msx = re.search(r"<span[^>]*>\s*((?:牡|牝|セン|騸)\d+)\s*</span>", b, re.S)
        sx = text(msx.group(1))
        rest = b[msx.end():]
        c3 = [text(x) for x in re.findall(r'<td colspan="3">([^<]*)</td>', rest)]
        c1 = [text(x) for x in re.findall(r'<td colspan="1">([^<]*)</td>', rest)]
        ms = re.match(r"(牡|牝|セン|騸)(\d+)", sx)
        tk = tokens(b)
        i = tk.index("距")
        def rc(lbl):
            if lbl not in tk:
                return None
            j = tk.index(lbl) + 1
            return "".join(tk[j:j + 4])
        rec = {"全成績": rc("全"), "ダート左成績": rc("左"), "ダート右成績": rc("右"),
               "当競馬場成績": rc("場"), "うち当距離成績": rc("距")}
        i = tk.index("距")
        best = tk[i + 5] if re.match(r"^\d+:\d\d\.\d$|^－$", tk[i + 5]) else None
        bestg = tk[i + 6] if best and len(tk) > i + 6 and re.match(r"^(良|稍|重|不)", tk[i + 6]) else None
        k = tk.index(sx)
        color, birth, wt = tk[k + 1], tk[k + 2], tk[k + 3]
        mwt = re.search(r"(\d+(?:\.\d)?)\s+(\d+-\d+-\d+-\d+)", wt)
        ow = re.search(r'<td class="odds_weight" rowspan="2">(.*?)</td>', b, re.S)
        owt = text(ow.group(1)) if ow else ""
        bw = re.search(r"(\d{3})\s*\(([-+]?\d+)\)", owt)
        inf = re.search(r'<td class="info"[^>]*>(.*?)</td>', b, re.S)
        inf = text(inf.group(1)) if inf else ""
        scratch = any(w in inf + owt for w in ("取消", "除外", "取止"))
        age = int(ms.group(2))
        mmdd = re.search(r"(\d\d)\.(\d\d)生", birth)
        rows.append({
            "競馬場": jo, "競走年月日": date, "レース番号": rno, "枠番": waku, "帽色": None,
            "馬番": umaban, "馬名": name, "性": ms.group(1), "齢": age, "毛色": color,
            "生年月日": int(f"{date // 10000 - age}{mmdd.group(1)}{mmdd.group(2)}") if mmdd else None,
            "父馬名": c3[0] if c3 else None, "母馬名": c3[1] if len(c3) > 1 else None,
            "母父馬名": c3[2].strip("（）") if len(c3) > 2 else None,
            "騎手名": jockey, "騎手所属": jarea, "負担重量": mwt.group(1) if mwt else None,
            "騎手成績": mwt.group(2) if mwt else None,
            "調教師": tm.group(1).strip() if tm else None, "調教師所属": tm.group(2) if tm else None,
            "馬主氏名": c1[0] if c1 else None, "生産牧場名": c1[1] if len(c1) > 1 else None,
            "馬体重": int(bw.group(1)) if bw else None, "馬体重増減": int(bw.group(2)) if bw else None,
            **rec, "最高タイム": best, "最高タイム良馬場": bestg,
            "着順": None, "タイム": None, "着差": None, "上がり3F": None, "人気": None,
            "_取消": scratch,
        })
    race = {"競馬場": jo, "競走年月日": date, "レース番号": rno, "発走時刻": start,
            "競走種類名称": grade, "レース名": title,
            "芝ダート区分": md.group(1) if md else "ダート", "回り": md.group(3) if md else None,
            "距離": int(md.group(2)) if md else (int(re.search(r"(\d+)m", z2h(info)).group(1)) if re.search(r"(\d+)m", z2h(info)) else None),
            "天候": tenki.group(1) if tenki else None, "馬場": baba.group(1) if baba else None,
            "頭数": len(rows), "条件": cond.group(1).strip() if cond else None,
            **{f"{n}着賞金(円)": prize[n - 1] for n in range(1, 6)}}
    return race, rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    date = int(args[0])
    hdir = sys.argv[sys.argv.index("--html") + 1] if "--html" in sys.argv else f"/tmp/keiba_html_{date}"
    if hdir in args:
        args.remove(hdir)
    out = args[1] if len(args) > 1 else os.path.join(os.path.dirname(__file__), "..", "data", "entries")
    os.makedirs(hdir, exist_ok=True)
    ds = f"{date // 10000}%2F{date // 100 % 100:02d}%2F{date % 100:02d}"
    top = get(BASE + f"TodayRaceInfoTop?k_raceDate={ds}", f"{hdir}/top.html")
    babas = sorted(set(re.findall(rf"RaceList\?k_raceDate={ds}&amp;k_babaCode=(\d+)", top)), key=int)
    races, horses = [], []
    for bc in babas:
        jo = BABA.get(bc, bc)
        rl = get(BASE + f"RaceList?k_raceDate={ds}&k_babaCode={bc}", f"{hdir}/rl_{bc}.html")
        body = text(rl[rl.find("<table"):])
        grades = {int(r): ("重賞" if g and "重賞" in g else "特別" if g else "普通")
                  for r, g in re.findall(r"(\d+)R \d+:\d\d (?:\S*変更\S* )?(重賞 |特別 |準重賞 )?", body)}
        rnos = sorted({int(x) for x in re.findall(rf"DebaTable\?k_raceDate={ds}&amp;k_raceNo=(\d+)&amp;k_babaCode={bc}", rl)})
        for r in rnos:
            t = get(BASE + f"DebaTable?k_raceDate={ds}&k_raceNo={r}&k_babaCode={bc}", f"{hdir}/d_{bc}_{r}.html")
            g = grades.get(r, "普通")
            race, rows = parse_card(t, jo, date, r, g)
            if g == "普通" and "特別" in race["レース名"]:
                race["競走種類名称"] = "特別"
            races.append(race)
            horses += rows
        print(jo, len(rnos), "R", sum(1 for h in horses if h["競馬場"] == jo), "頭")
    hl = pd.DataFrame(horses)
    sc = hl[hl["_取消"]]
    if len(sc):
        print("取消・除外:", ", ".join(f"{a.競馬場}{a.レース番号}R {a.馬番}{a.馬名}" for a in sc.itertuples()))
    hl = hl[~hl["_取消"]].drop(columns="_取消")
    hl.to_csv(f"{out}/{date}_horselist.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(races).to_csv(f"{out}/{date}_racelist.csv", index=False, encoding="utf-8-sig")
    print("→", f"{out}/{date}_horselist.csv", len(hl), "頭 /", len(races), "レース")


if __name__ == "__main__":
    main()

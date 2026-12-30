"""Tekrar döngüsü oranı: tekrar.py <jsonl>... (uzun metinde 8 kelimelik öbeklerin %20'sinden fazlası tekrar)"""
import json,sys,re
def loop(a):
    w=re.findall(r"\w+",a.lower()); g=[tuple(w[i:i+8]) for i in range(len(w)-7)]
    return len(g)>15 and 1-len(set(g))/len(g)>.2
if __name__=="__main__":
    assert loop("bir iki üç dört beş altı yedi sekiz dokuz on "*6) and not loop(" ".join(map(str,range(100))))
    for f in sys.argv[1:]:
        r={}
        for l in open(f):
            d=json.loads(l)
            if d.get("messages"): t=d.get("tur","egitim"); a=d["messages"][-1]["content"]
            else: t=d["id"].split("-")[0]; a=d["a"]
            r.setdefault(t,[]).append(loop(a))
        print(f,{t:f"{sum(v)}/{len(v)}" for t,v in r.items()})

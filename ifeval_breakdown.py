"""IFEval kural kırılımı: kural.py <cevap.jsonl>... (her kural için geçme yüzdesi)"""
import sys,json; sys.path.insert(0,"ev")
from bench import items,ok
from collections import defaultdict
Q=[q for q in items() if q["test"]=="ifeval"]; T=defaultdict(dict); L=[]
for f in sys.argv[1:]:
    A={d["id"]:d for d in map(json.loads,open(f))}; r=defaultdict(list); cut=[]; ln=[]
    for q in Q:
        d=A[q["id"]]; cut.append(d.get("fin")=="length"); ln.append(len(d["a"]))
        for i,k in zip(q["ins"],q["kw"]): r[i.split(":")[1]].append(ok(i,k,d["a"],q["prompt"]))
    for t,v in r.items(): T[t][f]=100*sum(v)/len(v); T[t]["n"]=len(v)
    L.append((f,"kesilen",sum(cut),"ort. uzunluk",sum(ln)//len(ln)))
for t,v in sorted(T.items(),key=lambda x:-x[1]["n"]): print(f"{t:30}{v['n']:4}",*(f"{v[f]:6.0f}" for f in sys.argv[1:]))
print(*L,sep="\n")

"""Build the prompts of five tests and score the answers (0-shot, chat mode). bench.py make <prompts.jsonl> | score <answers.jsonl>...  Own scorer: not directly comparable with model card scores. Prompts and answer patterns are Turkish on purpose."""
import ast,json,math,re,sys
def P(s):
    if not isinstance(s,str): return s
    try: return json.loads(s)
    except Exception: return ast.literal_eval(s)
low=lambda s:s.replace("I","ı").replace("İ","i").lower()
up=lambda s:s.replace("i","İ").replace("ı","I").upper()
W=lambda s:re.findall(r"\w+(?:['’]\w+)?",s)
def items():
    import pyarrow.parquet as pq
    L="ABCDEFGH"; o=[]
    def mc(t,i,intro,q,ch,g): o.append(dict(id=f"{t}-{i}",test=t,gold=L[g],n=len(ch),max_tokens=48,prompt=f"{intro}\n\n{q}\n\n"+"\n".join(f"{L[j]}) {c}" for j,c in enumerate(ch))+"\n\nYalnız doğru seçeneğin harfini yaz."))
    for i,d in enumerate(json.load(open("tests/ARC-Challenge-TR/ARC-Challenge-TR.json"))):
        c=P(d["choices translated"]); mc("arc",i,"Aşağıdaki soruyu cevapla.",d["question translated"],c["text"],[str(x) for x in c["label"]].index(str(d["answerKey"])))
    for i,d in enumerate(json.load(open("tests/Hellaswag-TR/HellaSwag-TR.json"))):
        c=P(d["choices"]); mc("hellaswag",i,"Aşağıdaki metnin en mantıklı devamını seç.",d["question"],[x["text"] for x in c],[str(x["label"]) for x in c].index(str(d["answer"])))
    for i,d in enumerate(json.load(open("tests/PIQA-TR/PIQA-TR.json"))["validation"]): mc("piqa",i,"Verilen amaç için daha doğru olan çözümü seç.",d["goal_tr"],[d["sol1_tr"],d["sol2_tr"]],int(d["label"]))
    for i,d in enumerate(json.load(open("tests/GSM8K-TR/test_translated.json"))["data"]): o.append(dict(id=f"gsm8k-{i}",test="gsm8k",gold=d["answer"].split("####")[-1].strip().replace(",",""),max_tokens=768,prompt=d["question translated"]+"\n\nAdım adım çöz. Son satıra yalnız 'Sonuç: ' ve ardından sayıyı yaz."))
    for i,d in enumerate(pq.read_table("tests/IFEval_tr/data/train-00000-of-00001.parquet").to_pylist()): o.append(dict(id=f"ifeval-{i}",test="ifeval",ins=P(d["instruction_id_list"]),kw=[{a:b for a,b in (k or {}).items() if b is not None} for k in P(d["kwargs"])],max_tokens=1280,prompt=d["prompt"]))
    return o
def letter(a,n):
    a=a.strip(); S="ABCDEFGH"[:n]
    m=re.match(rf"[\s*(\"']*([{S}])(?![\w'’])",a) or re.search(rf"(?:cevap|yanıt|seçenek|şık)\w*[^\w\n]{{0,6}}\s*[*(]*([{S}])(?!\w)",a,re.I) or re.search(rf"boxed\{{\W*(?:text\W*)?([{S}])(?!\w)",a) or re.search(rf"(?<!\w)([{S}])\)",a)
    return m and m.group(1).upper()
def num(a):
    m=re.findall(r"sonu[cç]\W{0,8}?\s*((?:(?!sonu[cç])[^\n])*)",a,re.I); c=[x for x in m if re.search(r"\d",x)]; z=re.findall(r"-?\d[\d.,]*",c[-1] if c else a)
    if not z: return None
    x=z[0] if c else z[-1]; x=x.rstrip(".,")
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?",x): x=x.replace(".","").replace(",",".")
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?",x): x=x.replace(",","")
    else: x=x.replace(",",".")
    try: return float(x)
    except ValueError: return None
R={"at least":lambda a,b:a>=b,"less than":lambda a,b:a<b}
paras=lambda a,sep:[x for x in re.split(sep,a) if x.strip()]
def ok(i,k,a,prompt):
    t=i.split(":")[1]; s=a.strip()
    if t=="number_words": return R[k["relation"]](len(W(a)),k["num_words"])
    if t=="number_sentences": return R[k["relation"]](len([x for x in re.split(r"(?<=[.!?…])[\"'”’)]*\s+|\n+",s) if W(x)]),k["num_sentences"])
    if t=="no_comma": return "," not in a
    if t=="frequency": return R[k["relation"]](len(re.findall(re.escape(low(k["keyword"])),low(a))),k["frequency"])
    if t=="letter_frequency": return R[k["let_relation"]](low(a).count(low(k["letter"])),k["let_frequency"])
    if t=="number_highlighted_sections": return len([x for x in re.findall(r"\*\*([^*\n]+)\*\*|(?<!\*)\*([^*\n]+)\*(?!\*)",a) if "".join(x).strip()])>=k["num_highlights"]
    if t=="turkish_lowercase": return a==low(a)
    if t=="turkish_capital": return a==up(a)
    if t=="quotation": return len(s)>1 and s[0] in "\"“" and s[-1] in "\"”"
    if t=="number_placeholders": return len(re.findall(r"\[[^\[\]\n]+\]",a))>=k["num_placeholders"]
    if t=="number_bullet_lists": return len(re.findall(r"^\s*(?:\*(?!\*)|-)\s*\S",a,re.M))==k["num_bullets"]
    if t=="existence": return all(low(x) in low(a) for x in k["keywords"])
    if t=="forbidden_words": return not any(re.search(r"\b"+re.escape(low(x))+r"\b",low(a)) for x in k["forbidden_words"])
    if t=="number_paragraphs": return len(paras(a,r"\s?\*\*\*\s?"))==k["num_paragraphs"]
    if t=="end_checker": return low(s.strip("\"“”' ")).endswith(low(k["end_phrase"].strip()))
    if t=="title": return any(x.strip() for x in re.findall(r"<<([^\n]+?)>>",a))
    if t=="postscript": return low(k["postscript_marker"]) in low(a)
    if t=="repeat_prompt": return low(s).startswith(low(k["prompt_to_repeat"].strip()))
    if t=="capital_word_frequency": return R[k["capital_relation"]](len([w for w in W(a) if w==up(w) and w!=low(w)]),k["capital_frequency"])
    if t=="constrained_response": return any(x in low(a) for x in("cevabım evet.","cevabım hayır.","cevabım belki."))
    if t=="json_format":
        try: json.loads(re.sub(r"^```(?:json)?|```$","",s,flags=re.I).strip()); return True
        except ValueError: return False
    if t=="two_responses": x=[y.strip() for y in paras(a,r"\*{6}")]; return len(x)==2 and x[0]!=x[1]
    if t=="nth_paragraph_first_word":
        x=paras(a,r"\n\s*\n"); n=k["nth_paragraph"]
        return len(x)==k["num_paragraphs"] and n<=len(x) and low((W(x[n-1]) or [""])[0])==low(k["first_word"])
    if t=="multiple_sections": return len(re.findall(re.escape(k["section_spliter"])+r"\s?\d+",a))>=k["num_sections"]
    raise KeyError(i)
def grade(q,a):
    if q["test"]=="ifeval": return bool(a.strip()) and all(ok(i,k,a,q["prompt"]) for i,k in zip(q["ins"],q["kw"]))
    if q["test"]=="gsm8k": x=num(a); return x is not None and abs(x-float(q["gold"]))<1e-4
    return letter(a,q["n"])==q["gold"]
def read_answers(f):
    """Read an answer file. For a model that thinks before every answer the thinking part is dropped; an answer cut before thinking ends counts as empty."""
    A={d["id"]:d for d in map(json.loads,open(f))}
    if sum("</think>" in d["a"] for d in A.values())>.1*len(A):
        for d in A.values(): d["a"]=d["a"].split("</think>",1)[1].strip() if "</think>" in d["a"] else ""
    return A
def unreadable(q,a): return letter(a,q["n"]) is None if "n" in q else num(a) is None if q["test"]=="gsm8k" else not a.strip()
def score(f,Q):
    A=read_answers(f); r={}; extra={"truncated":0,"unreadable":0}
    for q in Q:
        if q["id"] not in A: continue
        d=A[q["id"]]; r.setdefault(q["test"],[]).append(grade(q,d["a"])); extra["truncated"]+=d.get("fin")=="length" and q["test"] in("gsm8k","ifeval")
        extra["unreadable"]+=("n" in q and letter(d["a"],q["n"]) is None) or (q["test"]=="gsm8k" and num(d["a"]) is None)
    m={t:100*sum(v)/len(v) for t,v in r.items()}; se={t:100*math.sqrt(max(1e-9,(p:=sum(v)/len(v))*(1-p))/len(v)) for t,v in r.items()}
    return m,se,{t:len(v) for t,v in r.items()},extra
def selftest():
    assert letter("B",4)=="B" and letter("**C) Tabak**",4)=="C" and letter("Doğru cevap: A",4)=="A" and letter("Bu soruda D) seçeneği",4)=="D" and letter("Bence",4) is None and letter("E",4) is None
    assert num("... 5 elma\nSonuç: 1.250 TL")==1250 and num("Sonuç: **70**")==70 and num("Sonuç: 12,5")==12.5 and num("toplam 3+4=7.")==7 and num("Sonuç: 1,250")==1250 and num("yok") is None
    assert num("yalnız 'Sonuç: ' ve sayıyı yaz. 3 * 60 = 180. Sonuç: 540")==540 and num("Sonuç: 14 torba")==14 and letter("cevap: b",4)=="B"
    assert ok("x:turkish_capital",{},"İYİ IŞIK","") and not ok("x:turkish_capital",{},"Iyi","") and ok("x:turkish_lowercase",{},"iyi ışık","")
    assert ok("x:two_responses",{},"a\n******\nb","") and ok("x:number_paragraphs",{"num_paragraphs":2},"a\n***\nb","") and ok("x:number_highlighted_sections",{"num_highlights":2},"*a* ve **b**","") and ok("x:number_bullet_lists",{"num_bullets":2},"* a\n* b","")
    assert ok("x:end_checker",{"end_phrase":"Nasıl?"},"x. Nasıl?\"","") and ok("x:nth_paragraph_first_word",{"num_paragraphs":2,"nth_paragraph":2,"first_word":"Özetle"},"a\n\nÖzetle b","") and ok("x:json_format",{},"```json\n{\"a\":1}\n```","")
if __name__=="__main__":
    selftest(); Q=items()
    if sys.argv[1]=="make":
        for q in Q:
            if q["test"]=="ifeval": [ok(i,k,"Test text.",q["prompt"]) for i,k in zip(q["ins"],q["kw"])]
            else: assert grade(q,q["gold"] if "n" in q else "Sonuç: "+q["gold"]),q["id"]
        with open(sys.argv[2],"w") as f: [f.write(json.dumps({k:q[k] for k in("id","test","prompt","max_tokens")},ensure_ascii=False)+"\n") for q in Q]
        print(len(Q),"prompts; gold answers got full score")
    else:
        for f in sys.argv[2:]:
            m,se,n,x=score(f,Q); four=[m[t] for t in("arc","gsm8k","hellaswag","piqa") if t in m]
            print(f.split("/")[-1].replace(".jsonl",""),{t:f"{m[t]:.1f}±{se[t]:.1f}" for t in m},"AVG4",round(sum(four)/len(four),1) if len(four)==4 else "-",n if min(n.values())<300 else "",x)

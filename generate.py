"""Run a model on all prompts (greedy, chat template). generate.py <model_dir> <output.jsonl>"""
import json,os,sys,time
CHATML="{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
if __name__=="__main__":
    from vllm import LLM,SamplingParams
    model_dir,output=sys.argv[1:3]; Q=[json.loads(l) for f in os.environ.get("QUESTIONS","prompts.jsonl").split(",") for l in open("/content/w/"+f)]
    if os.environ.get("N"): Q=Q[::len(Q)//int(os.environ["N"])]
    t=time.time(); L=LLM(model_dir,dtype="bfloat16",max_model_len=4096,gpu_memory_utilization=.94,enable_prefix_caching=True,**({"quantization":os.environ["Q8"]} if os.environ.get("Q8") else {})); T=L.get_tokenizer(); own=bool(getattr(T,"chat_template",None)); print("loaded in",round(time.time()-t),"s; own chat template:",own,flush=True)
    t=time.time(); sp=[SamplingParams(temperature=0,repetition_penalty=float(os.environ.get("PEN",1)),max_tokens=q["max_tokens"],stop=["<|im_end|>","<|im_start|>"]) for q in Q]
    R=L.chat([q.get("messages") or [{"role":"user","content":q["prompt"]}] for q in Q],sp,chat_template=None if own else CHATML,chat_template_kwargs={"enable_thinking":False})
    n=sum(len(r.outputs[0].token_ids) for r in R)
    with open(output,"w") as f:
        for q,r in zip(Q,R): f.write(json.dumps({"id":q["id"],"a":r.outputs[0].text,"fin":r.outputs[0].finish_reason},ensure_ascii=False)+"\n")
    print("generated",os.path.basename(output),len(Q),"prompts in",round(time.time()-t),"s",round(n/(time.time()-t)),"tok/s",flush=True)

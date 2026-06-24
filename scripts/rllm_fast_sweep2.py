import json, numpy as np
from collections import defaultdict
from baselines.RouteLLM.controller import Controller

DATA="baselines/RouteLLM/data/seed42_split0.7_gpt-5__vs__gemini-2.5-flash"
samples=json.load(open(f"{DATA}/pairwise_test.json"))
print(f"{len(samples)} test samples", flush=True)

cfg=json.load(open("baselines/RouteLLM/router_eval_config.json"))
ctrl=Controller(routers=["mf"], strong_model="gpt-5", weak_model="gemini-2.5-flash", config=cfg, progress_bar=False)
r=ctrl.routers["mf"]

wr=[]
for i,s in enumerate(samples):
    p=s.get("prompt") or s.get("origin_query")
    wr.append(r.calculate_strong_win_rate(p))
    if (i+1)%500==0: print(f"  scored {i+1}/{len(samples)}", flush=True)
wr=np.array(wr)
np.save(f"{DATA}/test_winrates.npy", wr)   # cache winrates
print("winrates saved", flush=True)

def fscore(x):
    try: return float(x)
    except: return 0.0

# CORRECT scoring: average the raw score (0/0.5/1), matching AvengersPro aggregator
pts=[]
for T in [round(i*0.05,2) for i in range(21)]:
    by_ds=defaultdict(lambda:{"s":0.0,"n":0}); tot_cost=0.0
    for s,w in zip(samples,wr):
        pred_a = w>=T
        sc = s.get("score_model_a") if pred_a else s.get("score_model_b")
        cost = float((s.get("cost_model_a") if pred_a else s.get("cost_model_b")) or 0.0)
        d=s.get("dataset_id","unk")
        by_ds[d]["s"]+= fscore(sc); by_ds[d]["n"]+=1
        tot_cost+=cost
    ds_acc=[100*v["s"]/v["n"] for v in by_ds.values() if v["n"]]
    pts.append({"threshold":T,"dataset_avg":float(np.mean(ds_acc)),"total_cost":tot_cost})
    print(f"T={T} acc={np.mean(ds_acc):.2f} cost=${tot_cost:.1f}", flush=True)

json.dump({"points":pts}, open("baselines/RouteLLM/results/routellm_sweep.json","w"), indent=2)
print("RLLM_SWEEP_DONE", flush=True)

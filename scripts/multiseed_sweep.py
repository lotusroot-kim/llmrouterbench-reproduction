import json, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from baselines.AvengersPro.balance_cluster_router import BalanceClusterRouter
from baselines.AvengersPro.simple_cluster_router import SimpleClusterRouter, SimpleClusterConfig

base_cfg = sys.argv[1]          # template config (paths get overridden per seed)
out_path = sys.argv[2]
seeds = [int(s) for s in sys.argv[3].split(",")]
alphas = [round(i*0.05,2) for i in range(21)]   # 0.00 .. 1.00

def datadir(seed): return f"baselines/AvengersPro/data/flagship_seed_{seed}/seed{seed}_split0.7"

# Pre-embed ALL unique queries across all seeds once
print("Collecting queries across seeds...", flush=True)
allq=set()
seed_data={}
tmpl = SimpleClusterConfig.from_file(base_cfg)
probe = BalanceClusterRouter(tmpl)
embedder = probe._create_embedding_generator()
for s in seeds:
    d=datadir(s)
    tr=[json.loads(l) for l in open(f"{d}/train.jsonl")]
    te=[json.loads(l) for l in open(f"{d}/test.jsonl")]
    seed_data[s]=(tr,te)
    for it in tr+te: allq.add(it["query"])
allq=list(allq)
print(f"Embedding {len(allq)} unique queries once (parallel)...", flush=True)
def emb_one(q): return q, np.array(embedder.generate_embedding(q).embeddings, dtype=float)
done=0
with ThreadPoolExecutor(max_workers=16) as ex:
    for q,e in ex.map(emb_one, allq):
        SimpleClusterRouter._global_embedding_cache[q]=e; done+=1
        if done%2000==0: print(f"  cached {done}/{len(allq)}", flush=True)
print("Cache ready.", flush=True)

# For each seed, build+evaluate for each alpha (embeddings cache-hit)
results={}  # alpha -> list of (acc, cost) across seeds
for s in seeds:
    tr,te=seed_data[s]
    for a in alphas:
        cfg=SimpleClusterConfig.from_file(base_cfg)
        cfg.train_data_path=f"{datadir(s)}/train.jsonl"
        cfg.test_data_path=f"{datadir(s)}/test.jsonl"
        cfg.baseline_scores_path=f"{datadir(s)}/baseline_scores.json"
        cfg.seed=s; cfg.performance_weight=a; cfg.cost_sensitivity=round(1-a,2)
        r=BalanceClusterRouter(cfg)
        r.build_cluster_model(tr)
        res=r.evaluate_routing(te)
        results.setdefault(a,[]).append((res["accuracy"], res["cost_analysis"]["total_cost"], res["cost_analysis"]["avg_cost_per_query"]))
    print(f"seed {s} done", flush=True)

# Average across seeds per alpha
summary=[]
for a in alphas:
    accs=[x[0] for x in results[a]]; costs=[x[1] for x in results[a]]; avgc=[x[2] for x in results[a]]
    summary.append({"alpha":a,"acc_mean":float(np.mean(accs)),"acc_std":float(np.std(accs)),
                    "cost_mean":float(np.mean(costs)),"avgcost_mean":float(np.mean(avgc)),
                    "n_seeds":len(accs)})
json.dump({"seeds":seeds,"summary":summary},open(out_path,"w"),indent=2)
best=max(summary,key=lambda x:x["acc_mean"])
print(f"\nBEST Avengers-Pro: alpha={best['alpha']} acc={best['acc_mean']:.2f}±{best['acc_std']:.2f} (paper target 68.58)")
for x in summary: print(f"  a={x['alpha']:.2f} acc={x['acc_mean']:.2f}±{x['acc_std']:.2f} cost=${x['cost_mean']:.1f}")
print("SWEEP_DONE", flush=True)

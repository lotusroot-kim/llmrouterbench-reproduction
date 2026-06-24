import json, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from baselines.AvengersPro.balance_cluster_router import BalanceClusterRouter
from baselines.AvengersPro.simple_cluster_router import SimpleClusterRouter, SimpleClusterConfig

cfg_path = sys.argv[1]; out_path = sys.argv[2]
base = SimpleClusterConfig.from_file(cfg_path)

tmp = BalanceClusterRouter(base)
train_data, test_data = tmp.load_and_split_data()
train_q = [d['query'] for d in train_data]
test_q  = [d['query'] for d in test_data]

print(f"Pre-embedding {len(train_q)} train + {len(test_q)} test (one time, parallel)...", flush=True)
embedder = tmp._create_embedding_generator()
allq = list(dict.fromkeys(train_q + test_q))

def emb_one(q):
    out = embedder.generate_embedding(q)
    return q, np.array(out.embeddings, dtype=float)

done = 0
with ThreadPoolExecutor(max_workers=16) as ex:
    for q, e in ex.map(emb_one, allq):
        SimpleClusterRouter._global_embedding_cache[q] = e
        done += 1
        if done % 1000 == 0: print(f"  cached {done}/{len(allq)}", flush=True)
print(f"Embedding cache ready: {len(SimpleClusterRouter._global_embedding_cache)} entries.", flush=True)

points = []
for pw in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.0]:
    cs = round(1.0 - pw, 3)
    cfg = SimpleClusterConfig.from_file(cfg_path)
    cfg.performance_weight = pw; cfg.cost_sensitivity = cs
    r = BalanceClusterRouter(cfg)
    r.build_cluster_model(train_data)
    res = r.evaluate_routing(test_data)
    acc = res['accuracy']; cost = res['cost_analysis']['total_cost']
    points.append({'performance_weight': pw, 'cost_sensitivity': cs,
                   'accuracy': acc, 'total_cost': cost,
                   'avg_cost_per_query': res['cost_analysis']['avg_cost_per_query']})
    print(f"pw={pw} cs={cs} -> acc={acc:.2f} cost=${cost:.3f}", flush=True)

json.dump({'points': points}, open(out_path,'w'), indent=2)
print("SWEEP_DONE", flush=True)

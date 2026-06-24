import json, glob, numpy as np
from collections import defaultdict
seeds=[42,3407,0,1,2]
def datadir(s): return f"baselines/AvengersPro/data/flagship_seed_{s}/seed{s}_split0.7"
BENCH="results/bench"
def find_or(dsid):
    return glob.glob(f"{BENCH}/{dsid}/*/openrouter/*.json")+glob.glob(f"{BENCH}/{dsid}/openrouter/*.json")
datasets=set()
for s in seeds:
    for it in open(f"{datadir(s)}/test.jsonl"): datasets.add(json.loads(it)["dataset"])
or_map=defaultdict(dict)
for dsid in datasets:
    fs=find_or(dsid)
    if not fs: continue
    fs.sort(); d=json.load(open(fs[-1]))
    for r in d["records"]:
        or_map[dsid][r["index"]]=(float(r.get("score",0) or 0), float(r.get("cost",0) or 0))
accs=[];costs=[]
for s in seeds:
    by=defaultdict(list)
    for it in open(f"{datadir(s)}/test.jsonl"):
        j=json.loads(it); by[j["dataset"]].append(j["index"])
    da=[];tc=0.0
    for dsid,idxs in by.items():
        if dsid not in or_map: continue
        svals=[]
        for ix in idxs:
            if ix in or_map[dsid]:
                sc,c=or_map[dsid][ix]; svals.append(sc*100); tc+=c   # CORRECT: average raw score
        if svals: da.append(np.mean(svals))
    if da: accs.append(np.mean(da)); costs.append(tc)
print(json.dumps({"openrouter_acc_mean":float(np.mean(accs)),"openrouter_totalcost_mean":float(np.mean(costs)),"n_seeds":len(accs)},indent=2))

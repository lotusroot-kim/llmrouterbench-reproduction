import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

seeds=[42,3407,0,1,2]
def datadir(s): return f"baselines/AvengersPro/data/flagship_seed_{s}/seed{s}_split0.7"
models=["claude-sonnet-4","deepseek-v3-0324","deepseek-v3.1-terminus","deepseek-r1-0528",
"gemini-2.5-flash","gemini-2.5-pro","gpt-5-chat","gpt-5","qwen3-235b-a22b-2507",
"qwen3-235b-a22b-thinking-2507","glm-4.6","kimi-k2-0905","intern-s1"]

sa={m:[] for m in models}; sc={m:[] for m in models}
for s in seeds:
    test=[json.loads(l) for l in open(f"{datadir(s)}/test.jsonl")]
    by=defaultdict(list)
    for it in test: by[it["dataset"]].append(it)
    for m in models:
        da=[];tc=0.0
        for ds,items in by.items():
            c=0;n=0
            for it in items:
                rec=it.get("records",{});us=it.get("usages",{})
                if m in rec:
                    n+=1;c+=float(rec[m])
                    cc=us.get(m,{}).get("cost") if isinstance(us.get(m),dict) else None
                    tc+= cc if isinstance(cc,(int,float)) and cc>=0 else 0.0
            if n: da.append(100*c/n)
        if da: sa[m].append(np.mean(da)); sc[m].append(tc)
singles={m:(np.mean(sc[m]),np.mean(sa[m])) for m in models if sa[m]}
gpt5=singles["gpt-5"]

S=json.load(open("baselines/AvengersPro/logs/multiseed_pareto.json"))["summary"]
ap=sorted([(x["cost_mean"],x["acc_mean"]) for x in S])
RL=json.load(open("baselines/RouteLLM/results/routellm_sweep.json"))["points"]
rl=sorted(set((round(p["total_cost"],2),round(p["dataset_avg"],2)) for p in RL))
GR=json.load(open("baselines/GraphRouter/graphrouter_points.json"))["points"]
gr=sorted([(p["total_cost"],p["dataset_avg"]) for p in GR])
HL=json.load(open("baselines/Best-route-llm/hybridllm_point.json"))
FG=json.load(open("baselines/FrugalGPT/frugalgpt_point.json"))
OR={"cost":82.54,"acc":49.14}

fig,ax=plt.subplots(figsize=(10.5,7.5))
sx=[v[0] for v in singles.values()]; sy=[v[1] for v in singles.values()]
ax.scatter(sx,sy,s=55,c="#bbb",alpha=0.85,zorder=3,label="Single models (13 flagship)")
for m,(cx,cy) in singles.items():
    ax.annotate(m.replace("-2507","").replace("a22b-",""),(cx,cy),fontsize=6,xytext=(3,3),textcoords="offset points",color="#888")
ax.scatter([gpt5[0]],[gpt5[1]],s=130,facecolors="none",edgecolors="red",linewidths=2,zorder=7,label="Best Single (GPT-5)")
ax.plot([p[0] for p in ap],[p[1] for p in ap],"o-",color="#1f77b4",lw=2.5,ms=6,zorder=6,label=f"Avengers-Pro (max {max(p[1] for p in ap):.1f}%)")
ax.plot([p[0] for p in rl],[p[1] for p in rl],"s--",color="#2ca02c",lw=1.8,ms=8,zorder=5,label="RouteLLM (binary)")
ax.plot([p[0] for p in gr],[p[1] for p in gr],"^--",color="#9467bd",lw=1.8,ms=9,zorder=5,label="GraphRouter (PF/BL/CF)")
ax.scatter([HL["total_cost"]],[HL["dataset_avg"]],marker="D",s=90,color="#ff7f0e",zorder=6,label="HybridLLM (binary)")
ax.scatter([FG["total_cost"]],[FG["dataset_avg"]],marker="P",s=120,color="#8c564b",zorder=6,label="FrugalGPT (cascade)*")
ax.scatter([OR["cost"]],[OR["acc"]],marker="*",s=300,color="#d62728",zorder=6,label="OpenRouter (no τ²)")

ax.set_xlabel("Total inference cost ($, test set)",fontsize=12)
ax.set_ylabel("Accuracy (Dataset-Avg, %)",fontsize=12)
ax.set_title("Figure 8 (reproduced): Pareto frontier — Performance vs Cost\nLLMRouterBench perf-cost · 13 flagship models · 6 routers overlaid",fontsize=10)
ax.legend(loc="lower right",fontsize=8)
ax.grid(True,alpha=0.3)
ax.text(0.01,0.01,"* FrugalGPT trained on reduced data (2k samples) for time; accuracy underestimated.",
        transform=ax.transAxes,fontsize=6.5,color="#666")
plt.tight_layout()
plt.savefig("baselines/AvengersPro/logs/figure8_pareto_reproduced.png",dpi=150)
print("SAVED 6-router figure")
print("FrugalGPT:", FG["dataset_avg"], "/", FG["total_cost"], "| HybridLLM:", HL["dataset_avg"],"/",HL["total_cost"])

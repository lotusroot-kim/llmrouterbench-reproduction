# LLMRouterBench — Reproduction

Reproduction of the **performance-cost routing results (Figure 8 / Table 8)** from
[LLMRouterBench](https://github.com/ynulihao/LLMRouterBench) on the *performance-cost setting*
(13 flagship models, 10 datasets), run on an 8× L40S (g6e.48xlarge) host.

This repo contains **only the reproduction artifacts** (scripts, result JSONs, configs, the
final figure) — not the upstream framework code. Run them on top of a checkout of the
upstream repo with the pre-collected `bench-release.tar.gz` data.

![Figure 8 reproduced](figure8_pareto_reproduced.png)

## Headline result — Avengers-Pro PerfGain / CostSave reproduced

Using **Dataset-Avg accuracy**, **5 random seeds (42, 3407, 0, 1, 2)**, and the paper's own
definitions (PerfGain/CostSave relative to GPT-5 Best Single):

| Metric    | Paper (Table 8) | This reproduction | 
|-----------|:---------------:|:-----------------:|
| **PerfGain** | 0.040 (4.0%) | **0.036 (3.6%)** |
| **CostSave** | 0.317 (31.7%) | **0.318 (31.8%)** |

- GPT-5 Best Single (5-seed): **65.71% / $125.6**
- Avengers-Pro best: **68.04%**; reaches **66.14% at $85.7** (beats GPT-5 accuracy at 31.8% lower cost)
- Definitions: `PerfGain = (best_router_acc − GPT5_acc)/GPT5_acc`;
  `CostSave = (GPT5_cost − min cost of router config with acc ≥ GPT5_acc)/GPT5_cost`

> Note: earlier wrong values (+13% / 89%) came from comparing Sample-Avg instead of Dataset-Avg,
> and from a single seed. The paper uses Dataset-Avg averaged over 5 seeds.

## Routers reproduced (Figure 8, Dataset-Avg / total test cost)

| Router | Result |
|---|---|
| **Avengers-Pro** | frontier, max **68.0%** (dominates) |
| RouteLLM (binary gpt-5↔gemini-flash) | 65.1% / $125 → 45.7% / $33 |
| HybridLLM (binary) | 64.8% / $121 |
| GraphRouter (PF/BL/CF) | 63.3% / $209 · 55.9% / $7.8 · 55.9% / $7.0 |
| OpenRouter (no τ²) | 49.1% / $82 |
| FrugalGPT (cascade)* | 45.6% / $0.42 (*reduced training; full run pending) |
| GPT-5 (Best Single) | 65.7% / $126 |

Paper conclusion reproduced: **Avengers-Pro Pareto-dominates all other routers and single models.**

## Contents

```
scripts/
  multiseed_sweep.py        # Avengers-Pro: 5-seed × 21-α (0..1 step .05) sweep → multiseed_pareto.json
  pareto_sweep.py           # single-seed Avengers-Pro Pareto sweep (embed-once + reuse)
  rllm_fast_sweep2.py       # RouteLLM: MF win-rate computed once, threshold sweep (correct 0/0.5/1 scoring)
  openrouter_point2.py      # OpenRouter point from bench records (raw-score averaging)
  frugalgpt_run_inner.py    # FrugalGPT scorer+cascade launcher (frozen gte-7B backbone)
  make_figure8_v6.py        # builds Figure 8 from all result JSONs
results/
  multiseed_pareto.json     # Avengers-Pro frontier (5-seed mean per α) — main result
  pareto_flagship_42.json   # single-seed frontier
  routellm_sweep.json       # RouteLLM threshold sweep
  graphrouter_points.json   # GraphRouter PF/BL/CF
  hybridllm_point.json      # HybridLLM operating point
  frugalgpt_point.json      # FrugalGPT cascade point (reduced-training)
configs/
  balance_flagship_42.json  # Avengers-Pro (balance_cluster_router) config, 13 flagship, K=64
  graphrouter_config.yaml   # hand-authored model feature/price + task descriptions (not in upstream)
figure8_pareto_reproduced.png
```

## Method notes

- **Embedding model**: `Alibaba-NLP/gte-Qwen2-7B-instruct` served via vLLM (the paper's embedder),
  exposed OpenAI-compatibly. Sweeps embed all unique queries once into a global cache, then re-run
  cluster build + eval per α (cache-hit) — avoids re-embedding per configuration.
- **Accuracy = Dataset-Avg** (unweighted mean over the ~10 datasets), matching the paper's "Avg".
- **Scoring gotcha**: ArenaHard (LLM-judge pairwise) scores are 0/0.5/1.0; accuracy must average the
  raw score (0.5 = half), not treat `score>0` as correct.
- **HybridLLM / FrugalGPT** use gte-Qwen2-7B which is incompatible with transformers≥5
  (needs `rope_theta`, `TRANSFORMERS_CACHE`, flash_attn). Solved with an isolated conda env
  (transformers 4.44) + a dummy `flash_attn` shim, and a frozen-backbone patch (train the head only)
  to fit a single 46 GB GPU.

## Citation

Upstream: Li et al., *LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing*,
arXiv:2601.07206.

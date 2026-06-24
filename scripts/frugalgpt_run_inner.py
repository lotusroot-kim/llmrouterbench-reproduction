import sys, runpy
gte=sys.argv[1]
sys.argv=["train_router_from_results.py",
"--train-jsonl","data/seed42_split0.7/train.jsonl",
"--test-jsonl","data/seed42_split0.7/test.jsonl",
"--local-base",gte,
"--output-dir","strategy/seed42_split0.7_full",
"--backbone-type","embedding","--pooling","last-token",
"--trust-remote-code","--bf16","--truncation-side","left",
"--epochs","1","--batch-size","16","--eval-batch-size","64","--grad-accum","2",
"--max-length","1024","--lr","3e-5","--seed","42",
"--cascade","--cascade-max-depth","2","--budget","0.02","--max-permutations","2000",
"--cascade-config","strategy/seed42_split0.7_full/cascade_config.json"]
runpy.run_path("train_router_from_results.py", run_name="__main__")

# 21. Results file
# Writes results.json (all tables, provenance, plan hash, item lists) and freezes the environment. Per-item rows are in rows_*.csv.
# The summary cell (20) reads the in-memory tables; the figures cell (22) reads this file; cell 23 zips everything.
import json, subprocess, sys
RESULTS["meta"]["items"]={t:[dict(inter=it["inter"],alt=it["alt_inter"]) for it in its] for t,its in ITEMS_BY_TASK.items()}
json.dump(jsafe(RESULTS),open("results.json","w"),indent=1,default=float)
json.dump({t:its for t,its in ITEMS_BY_TASK.items()},open("items.json","w"),indent=1,default=str)
subprocess.run([sys.executable,"-m","pip","freeze"],stdout=open("requirements.txt","w"),check=False)
done=[k for k in RESULTS if k not in ("meta","provenance","plan")]
print("experiments recorded:",", ".join(done))
print("elapsed minutes per cell:",RESULTS["meta"].get("elapsed_min",{}))
print("\nsaved results.json, items.json, ANALYSIS_PLAN.json, requirements.txt and rows_*.csv; cell 23 zips them with the figures")

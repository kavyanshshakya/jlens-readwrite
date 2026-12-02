# merge_models.py: one table and one figure across models, from their results.json files.
# usage: python merge_models.py            (finds every results.json under the current directory)
#        python merge_models.py a/results.json b/results.json
import json, sys, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
paths=sys.argv[1:] or sorted(glob.glob("**/results.json",recursive=True))
assert paths, "no results.json found; pass paths or run from the directory that holds results/<model>/results.json"
R={json.load(open(p))["meta"]["model"].split("/")[-1]:json.load(open(p)) for p in paths}
print("models:",", ".join(f"{m} ({p})" for m,p in zip(R,paths)))
def rate(d,k,n="n"): return f"{d[k]}/{d[n]}" if d else "n/a"
rows=[("E3 currency swap x1 produced",lambda r:rate(r["e3"]["currency"]["swap x1"],"hit")),
      ("E3 currency add-target x1 said",lambda r:rate(r["e3"]["currency"]["add target @N x1"],"said")),
      ("E3 currency random x1 kept",lambda r:rate(r["e3"]["currency"]["random @N x1"],"kept")),
      ("E3 alias swap x1 produced",lambda r:rate(r["e3"]["alias"]["swap x1"],"hit")),
      ("E3 language swap x1 produced",lambda r:rate(r["e3"]["language"]["swap x1"],"hit")),
      ("E4 probe-swap paper x1 produced",lambda r:rate(r["e4"]["probe_swap"]["paper x1"],"k")),
      ("E4 probe-swap paper x1 top-1",lambda r:rate(r["e4"]["probe_swap"]["paper x1"],"top1")),
      ("E4 probe-swap random",lambda r:rate(r["e4"]["probe_swap"]["random @N x2"],"k")),
      ("E4 flexible paper x1 produced",lambda r:rate(r["e4"]["flexible"]["paper x1"],"k")),
      ("E1 verbal report swap x1 top-5",lambda r:rate(r["e1"]["swap x1"],"top5")),
      ("E1 random top-5",lambda r:rate(r["e1"]["random @N x1"],"top5")),
      ("E10 answer component only",lambda r:rate(r["e10"]["par"],"k")),
      ("E10 vector minus answer component",lambda r:rate(r["e10"]["perp"],"k")),
      ("E6 top-10 frame kept",lambda r:rate(r["e6"]["top10 J-space"],"kept")),
      ("E6 random-10 matched kept",lambda r:rate(r["e6"]["rand10 matched"],"kept")),
      ("E12 lens top-1",lambda r:f"{100*r['e12']['J-lens']['top1']:.1f}%"),
      ("E12 probe top-1",lambda r:f"{100*r['e12']['probe']['top1']:.1f}%"),
      ("E12 chance top-1",lambda r:f"{100*r['e12']['random directions (chance)']['top1']:.1f}%"),
      ("E12 lens false attribution",lambda r:f"{100*r['e12']['J-lens']['false_attribution']:.0f}%"),
      ("E11 onset intermediate / answer",lambda r:f"{r['e11']['onset_int']:.0f}% / {r['e11']['onset_ans']:.0f}%"),
      ("E8 lens write vs gradient write",lambda r:f"{r['e8']['write J (target currency)']['k']} vs {r['e8']['write gradient (ceiling)']['k']} of {r['e8']['write J (target currency)']['n']}"),
      ("band used",lambda r:str(r["meta"]["band"]))]
names=list(R); w=max(len(n) for n,_ in rows)
print(f"{'':{w}s} | "+" | ".join(f"{m:>16s}" for m in names))
for n,f in rows:
    vals=[]
    for m in names:
        try: vals.append(f(R[m]))
        except Exception: vals.append("n/a")
    print(f"{n:{w}s} | "+" | ".join(f"{v:>16s}" for v in vals))
# figure: swap vs random vs add-said per model on the currency task
fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(len(names)); wd=0.25
for off,key,field,lab,color in ((-wd,"swap x1","hit","swap: target produced","#20242A"),(0,"random @N x1","hit","random: target produced","#C9CED2"),(wd,"add target @N x1","said","add target: intermediate said","#E08A2E")):
    ys=[R[m]["e3"]["currency"][key][field]/R[m]["e3"]["currency"][key]["n"] for m in names]; ax.bar(x+off,ys,wd,label=lab,color=color)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0,1); ax.set_ylabel("fraction of items"); ax.set_title("E3 currency task, alpha 1, across models"); ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.15),ncol=3,frameon=False)
fig.tight_layout(); fig.savefig("cross_model_e1.png",dpi=200,bbox_inches="tight"); fig.savefig("cross_model_e1.pdf",bbox_inches="tight"); print("saved cross_model_e1.png/.pdf")

# 19. E14  Sampling robustness of the produced-answer criterion
# Question : every produced-answer number above is greedy. Does the picture change with sampled answers?
# Design   : the two headline arms on the currency task (the paper's swap at alpha 1, add the target's lens vector at
#            the swap norm), five sampled four-token answers per item at temperature 0.7, same sites and band.
# Metric   : fraction of samples naming the target currency, the injected country, and the true currency.
# Output   : results.json["e14"]; rows_e14.csv.
import numpy as np, torch, torch.nn.functional as F
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]; rows=[]
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); posn=content_positions(ids,CAPP(it["cap"]))
    vs={l:lensvec(l,sid(it["ctry"])) for l in BAND}; vt={l:lensvec(l,sid(it["actry"])) for l in BAND}
    arms={"clean":{},"swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},
          "add target @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND}}
    for name,fns in arms.items():
        with Intervene(fns,posn,ids): outs=sample_answers(ids,n=CONFIG["sample_n"],temp=CONFIG["sample_temp"])
        rows.append(dict(item=it["ctry"],arm=name,target=np.mean([hit_str(o,it["acurr"]) for o in outs]),said=np.mean([hit_str(o,it["actry"],"exact") for o in outs]),kept=np.mean([hit_str(o,it["curr"]) for o in outs]),samples="|".join(o.replace("\n"," ")[:20] for o in outs)))
rows_csv("e14",rows)
print(f"E14 | n={len(ITEMS)} items x {CONFIG['sample_n']} samples at T={CONFIG['sample_temp']}\n")
print(f"  {'arm':18s} {'target named':>13s} {'injected said':>14s} {'true kept':>10s}")
out={}
for name in ("clean","swap x1","add target @N x1"):
    r=[x for x in rows if x["arm"]==name]
    print(f"  {name:18s} {100*np.mean([x['target'] for x in r]):12.1f}% {100*np.mean([x['said'] for x in r]):13.1f}% {100*np.mean([x['kept'] for x in r]):9.1f}%")
    out[name]=dict(target=float(np.mean([x['target'] for x in r])),said=float(np.mean([x['said'] for x in r])),kept=float(np.mean([x['kept'] for x in r])),n=len(r))
log("e14",out)

# 6c. E3c  The low-loading complement
# Question : PIN keeps the highest-loading items so the paper's account of swap failures gets its best chance. What happens
#            on the items that were left out, where the intermediate is less present along its lens direction?
# Design   : the usable currency items not selected in PIN (up to 48), given alt targets by the same rule, and the three
#            headline arms of E3 at alpha 1 (the swap, add the target at the swap norm, a random direction at that norm),
#            same sites and band.
# Scoring  : as E3. Loading is reported so the two item sets can be compared directly.
# Output   : results.json["e3c"]; rows_e3c.csv.
import numpy as np, torch, torch.nn.functional as F
PROMPT_MODE,capp=CAPP_BY_TASK["currency"]; mm=TASKS["currency"]
comp=COMPLEMENT_BY_TASK.get("currency",[])
if len(comp)<8: print(f"E3c skipped: only {len(comp)} unselected items"); comp=[]
items=[]
if comp:
    def alt_ok(it,alt):
        if alt["ans"]==it["ans"] or set(sid(it["ans"]))&set(sid(alt["ans"])): return False
        if alt["inter"].lower()[:4]==alt["ans"].lower()[:4]: return False
        ids_=encode(capp(it["cue"])); lg=logits_last(ids_); return rank_of(lg,sid(alt["ans"]))>=3 and hit_str(greedy(ids_),alt["ans"],mm)==0
    half=len(comp)//2
    for i,it in enumerate(comp):
        alt=next((comp[(i+half+k)%len(comp)] for k in range(len(comp)) if alt_ok(it,comp[(i+half+k)%len(comp)])),None)
        if alt is None: continue
        d=dict(it); d.update(alt_inter=alt["inter"],alt_ans=alt["ans"]); items.append(d)
        if len(items)>=CONFIG["n_max_items"]: break
g=torch.Generator(device=dev).manual_seed(0); RND={l:F.normalize(torch.randn(DM,generator=g,device=dev),dim=0) for l in BAND}
rows=[]
for it in items:
    ids=encode(capp(it["cue"])); posn=content_positions(ids,capp(it["cue"])); T_ids,A_ids=sid(it["alt_ans"]),sid(it["ans"])
    g0,lg0=greedy_with_logits(ids); base_lp=float(max(torch.log_softmax(lg0,-1)[i] for i in T_ids))
    vs={l:lensvec(l,sid(it["inter"])) for l in BAND}; vt={l:lensvec(l,sid(it["alt_inter"])) for l in BAND}
    N=lambda l,hc: swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True)
    arms={"swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},
          "add target @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],N(l,hc))) for l in BAND},
          "random @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],N(l,hc))) for l in BAND}}
    for name,fns in arms.items():
        with Intervene(fns,posn,ids) as hk: sc=score(ids,it["alt_ans"],T_ids,mm,base_lp,it["ans"],A_ids,it["alt_inter"])
        sc.update(item=it["inter"],target=it["alt_inter"],arm=name,ratio=hk.ratio(),load=it["loading"]); rows.append(sc)
rows_csv("e3c",rows)
out={"n":len(items),"loading_median":float(np.median([it["loading"] for it in items])) if items else float("nan"),
     "selected_loading_median":float(np.median([it["loading"] for it in ITEMS_BY_TASK["currency"]]))}
print(f"E3c | complement n={len(items)} | loading median {out['loading_median']:+.3f} (selected set {out['selected_loading_median']:+.3f})")
if items:
    print(f"  {'arm':18s} {'produced':>9s} {'contains':>9s} {'top-1':>7s} {'d logp':>7s}   {'kept':>6s} {'said':>6s}  ratio  overflow")
    for name in arms:
        r=[x for x in rows if x["arm"]==name]; n=len(r); k=sum(x["hit"] for x in r); kc=sum(x["hit_contains"] for x in r); k1=sum(x["top1"] for x in r); kt=sum(x["kept"] for x in r); sd=sum(x["said"] for x in r)
        print(f"  {name:18s} {k:3d}/{n:<3d}   {kc:3d}/{n:<3d}   {k1:3d}/{n:<3d} {med([x['dlp_t'] for x in r]):+7.2f}   {kt:3d}/{n:<3d} {sd:3d}/{n:<3d}  {med([x['ratio'] for x in r]):.3f}  {n_bad(r):2d}")
        out[name]=dict(n=n,hit=k,hit_contains=kc,top1=k1,dlp=med([x['dlp_t'] for x in r]),kept=kt,said=sd,overflowed=n_bad(r))
log("e3c",out)

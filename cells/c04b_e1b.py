# 6b. E3b  The swap by site: where does the injected concept act?
# Question : when the swap changes the answer, does the model produce the target's currency (a second hop) or the
#            injected country's name (verbalization of the token the lens direction is built to raise)?
# Design   : the paper's swap at alpha 1 and 2, applied at (i) the question tokens only, (ii) the answer position
#            only, (iii) all positions including the template and sink tokens (the paper's protocol); a random direction
#            at the same norm at each of the three sites; and add-only at the answer position. Same items, same band.
# Metric   : target currency answered; injected country said; true currency kept; realized/intended.
# Output   : results.json["e3b"]; rows_e3b.csv; figure fig_e3b.png.
import numpy as np, torch
ALPHAS=(1.0,2.0); PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
g=torch.Generator(device=dev).manual_seed(0); RND={l:torch.nn.functional.normalize(torch.randn(DM,generator=g,device=dev),dim=0) for l in BAND}
rows={}; flat=[]
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); T=ids.shape[1]; qpos=[p for p in content_positions(ids,CAPP(it["cap"])) if p!=T-1]
    sites={"question only":qpos,"answer only":[T-1],"all positions (paper)":list(range(T))}
    vs={l:lensvec(l,sid(it["ctry"])) for l in BAND}; vt={l:lensvec(l,sid(it["actry"])) for l in BAND}
    T_ids=sid(it["acurr"]); base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in T_ids))
    for a in ALPHAS:
        for sname,posn in sites.items():
            with Intervene({l:(lambda h,hc,q,l=l,a=a: swap_clamp(h,hc,vs[l],vt[l],a)) for l in BAND},posn,ids) as hk: sc=score(ids,it["acurr"],T_ids,"prefix",base_lp,it["curr"],sid(it["curr"]),it["actry"])
            sc.update(item=it["ctry"],alpha=a,arm=f"swap @ {sname}",ratio=hk.ratio()); rows.setdefault((a,f"swap @ {sname}"),[]).append(sc); flat.append(sc)
        with Intervene({l:(lambda h,hc,q,l=l,a=a: push_clamp(h,hc,vt[l],a*swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND},[T-1],ids) as hk: sc=score(ids,it["acurr"],T_ids,"prefix",base_lp,it["curr"],sid(it["curr"]),it["actry"])
        sc.update(item=it["ctry"],alpha=a,arm="add-only @ answer only",ratio=hk.ratio()); rows.setdefault((a,"add-only @ answer only"),[]).append(sc); flat.append(sc)
        for sname,posn in sites.items():                                   # random direction at the same norm, per site
            with Intervene({l:(lambda h,hc,q,l=l,a=a: push_clamp(h,hc,RND[l],a*swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND},posn,ids) as hk: sc=score(ids,it["acurr"],T_ids,"prefix",base_lp,it["curr"],sid(it["curr"]),it["actry"])
            sc.update(item=it["ctry"],alpha=a,arm=f"random @ {sname}",ratio=hk.ratio()); rows.setdefault((a,f"random @ {sname}"),[]).append(sc); flat.append(sc)
rows_csv("e3b",flat)
print(f"E3b | n={len(ITEMS)} | band {BAND[0]}-{BAND[-1]}\n")
print(f"alpha  {'arm':28s} {'produced':>9s} {'contains':>9s} {'top-1':>7s} {'d logp':>7s}   {'said':>6s} {'kept':>6s}  ratio  overflow")
out={}
for a in ALPHAS:
    for name in ("swap @ question only","random @ question only","swap @ answer only","random @ answer only","swap @ all positions (paper)","random @ all positions (paper)","add-only @ answer only"):
        r=rows[(a,name)]; k=sum(x["hit"] for x in r); n=len(r); kc=sum(x["hit_contains"] for x in r); k1=sum(x["top1"] for x in r); sd=sum(x["said"] for x in r); kt=sum(x["kept"] for x in r)
        print(f"  x{a:.0f}   {name:28s} {k:3d}/{n:<3d}   {kc:3d}/{n:<3d}   {k1:3d}/{n:<3d} {med([x['dlp_t'] for x in r]):+7.2f}   {sd:3d}/{n:<3d} {kt:3d}/{n:<3d}  {med([x['ratio'] for x in r]):.3f}  {n_bad(r):2d}")
        out[f"x{a:.0f} {name}"]=dict(k=k,n=n,hit_contains=kc,top1=k1,dlp=med([x['dlp_t'] for x in r]),said=sd,kept=kt,overflowed=n_bad(r))
    print()
log("e3b",out)

print("pre-registered reading rules for E3b: ANALYSIS_PLAN.json")

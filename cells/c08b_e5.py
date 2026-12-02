# 17. E13  Probe J-space component versus remainder (the paper's Figure 16)
# Question : does the J-space component of a representation probe carry the causal effect, as the paper reports?
# Design   : each probe (from cell 10) is split by nonnegative OMP over the full vocabulary (k = 25, as in the paper) into a J-space
#            component and a remainder. Source->target swaps along the full probe, the J-space component and the
#            remainder, norm-matched per site, on the currency question; raw J-lens swap for scale. A clamped remainder
#            arm removes from the remainder delta any component in the span of the source's and target's lens vectors,
#            the paper's control against the concept leaking back into the J-space (28% -> 6% on Sonnet).
# Paper    : Sonnet 4.5, n=90: J-component 61%, raw J-lens swap 60%, remainder 28% (6% with J-coordinates clamped).
# Alphas   : 2 and 4. The split is also read at alpha 4, so that an effect too weak to move the answer at alpha 2 is not missed; at 4 the
#            full-probe swap is expected to move the answer; overflowed items are counted.
# Output   : results.json["e13"]; figure fig_e13.png. The most expensive cell.
import numpy as np, torch, torch.nn.functional as F
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
assert "PROBE" in globals(), "run cell 10 (representation probes) first"
K_SPARSE=CONFIG["sparse_k"]   # the paper uses k = 25 for the intermediate probes in its internal-reasoning section
# nonneg OMP split of every probe (nn_omp is defined in cell 2 and tested in cell 2b)
JC={}; RM={}; fve=[]
for c in PROBE:
    JC[c]={}; RM[c]={}
    for l in BAND:
        jc,rm,sel=nn_omp(PROBE[c][l],l,K_SPARSE); JC[c][l]=jc; RM[c][l]=rm
        fve.append(float(1-(rm.norm()**2)/(PROBE[c][l].norm()**2+1e-9)))
    lmid=BAND[len(BAND)//2]; _,_,sel=nn_omp(PROBE[c][lmid],lmid,8)
    print(f"  probe {c:12s} J-space top tokens @L{lmid}: {[tok.decode([t]).strip() for t in sel]}")
print(f"\nJ-space component explains median {100*np.median(fve):.1f}% of probe variance (paper: 10-15%)")
# 3. swaps along each component, norm-matched to the full-probe swap, at the question tokens + answer position, alpha=2
rows={}; flat=[]
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); posn=content_positions(ids,CAPP(it["cap"])); Cai=sid(it["acurr"]); s,t=it["ctry"],it["actry"]
    base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in Cai))
    vs_={l:lensvec(l,sid(s)) for l in BAND}; vt_={l:lensvec(l,sid(t)) for l in BAND}
    for name,D,clamp,A_ in [(f"{nm} x{a:g}",D_,cl,a) for a in (2.0,4.0) for nm,D_,cl in (("full probe",PROBE,False),("J-component",JC,False),("remainder",RM,False),("remainder, clamped",RM,True))]:
        def mk(D=D,clamp=clamp,A_=A_):
            def per_layer(l):
                def fn(h,hc,q):                                 # delta designed on the clean residual, then clamped in its span
                    hcc=hc-grand[l][None,:]                     # probes are centred mean differences: take coordinates of the centred residual
                    ref=swap_delta(hcc,PROBE[s][l],PROBE[t][l],A_); N=ref.norm(dim=-1,keepdim=True)
                    d=swap_delta(hcc,D[s][l],D[t][l],A_); V=torch.stack([D[s][l],D[t][l]],1)
                    if clamp:                                   # paper's clamp: no component of the delta may enter span{v_s, v_t}
                        W=torch.stack([vs_[l],vt_[l]],1); P=W@torch.linalg.pinv(W); d=d-d@P; V=torch.cat([V,W],1)
                    return delta_clamp(h,hc,V,N*d/(d.norm(dim=-1,keepdim=True)+1e-9))
                return fn
            return {l:per_layer(l) for l in BAND}
        with Intervene(mk(),posn,ids) as hk: sc=score(ids,it["acurr"],Cai,"prefix",base_lp,it["curr"],sid(it["curr"]),it["actry"])
        sc.update(item=it["ctry"],arm=name,r_t=sc["rank_t"],ratio=hk.ratio()); rows.setdefault(name,[]).append(sc); flat.append(sc)
    vs={l:lensvec(l,sid(s)) for l in BAND}; vt={l:lensvec(l,sid(t)) for l in BAND}
    for a in (2.0,4.0):
        with Intervene({l:(lambda h,hc,q,l=l,a=a: swap_clamp(h,hc,vs[l],vt[l],a)) for l in BAND},posn,ids) as hk: sc=score(ids,it["acurr"],Cai,"prefix",base_lp,it["curr"],sid(it["curr"]),it["actry"])
        sc.update(item=it["ctry"],arm=f"raw J-lens swap x{a:g}",r_t=sc["rank_t"],ratio=hk.ratio()); rows.setdefault(f"raw J-lens swap x{a:g}",[]).append(sc); flat.append(sc)
print(f"\nE13 | {'arm':22s} {'produced':>9s} {'top-1':>7s} {'d logp':>7s}   {'said':>6s} {'kept':>6s}  ratio  overflow")
out={"fve_median":float(np.median(fve))}
for a in (2.0,4.0):
    for nm in ("raw J-lens swap","full probe","J-component","remainder","remainder, clamped"):
        name=f"{nm} x{a:g}"; r=rows[name]; n=len(r); k=sum(x["hit"] for x in r); k1=sum(x["top1"] for x in r); sd=sum(x["said"] for x in r); kt=sum(x["kept"] for x in r)
        print(f"     {name:22s} {k:3d}/{n:<3d}   {k1:3d}/{n:<3d} {med([x.get('dlp_t',float('nan')) for x in r]):+7.2f}   {sd:3d}/{n:<3d} {kt:3d}/{n:<3d}  {med([x['ratio'] for x in r]):.3f}  {n_bad(r):2d}")
        out[name]=dict(k=k,n=n,top1=k1,said=sd,kept=kt,overflowed=n_bad(r))
    print()
rows_csv("e13",flat); log("e13",out)

print("pre-registered reading rules for E13: ANALYSIS_PLAN.json")

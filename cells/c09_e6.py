# 11. E7  Lens, probe and logit-lens directions at matched norm, read and write
# Question : the lens direction J^T(gamma u) is a sensitivity direction by construction; the probe direction is a
#            representation direction. Which reads the concept and which writes it, at the same strength?
# Design   : at the answer position, across the band: d_J (lens), d_P (the probe from cell 10), d_L (logit lens).
#            read arm removes the source along d; write arm adds the target along d; both at the same per-site norm N
#            used everywhere else, the norm of the alpha-1 swap delta at that site, so E3, E7 and E8 are comparable.
#            Also cos(d_J, d_P), cos(d_J, d_L), cos(d_P, d_L) and the loading of h on d_J and d_P.
# Metric   : read: true currency still answered, and the true answer's first-subtoken rank. write: target currency answered.
# Output   : results.json["e7"]; rows_e7.csv; figure fig_e7.png.
import numpy as np, torch, torch.nn.functional as F
assert "PROBE" in globals(), "run cell 10 (representation probes) first"
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
cos=[]; cosJL=[]; cosPL=[]; loadJ=[]; loadP=[]; rows={}; flat=[]
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); T=ids.shape[1]; posn=[T-1]; Ci,Cai=sid(it["curr"]),sid(it["acurr"]); s,t=it["ctry"],it["actry"]
    c=cache_all(ids,BAND)
    dJs={l:lens_dir(l,sid(s)) for l in BAND}; dJt={l:lens_dir(l,sid(t)) for l in BAND}
    dPs={l:F.normalize(PROBE[s][l],dim=0) for l in BAND}; dPt={l:F.normalize(PROBE[t][l],dim=0) for l in BAND}
    dLs=F.normalize(uvec(sid(s)),dim=0); dLt=F.normalize(uvec(sid(t)),dim=0)          # logit-lens direction (J = I)
    vsw={l:lensvec(l,sid(s)) for l in BAND}; vtw={l:lensvec(l,sid(t)) for l in BAND}
    Nl={l:float(swap_delta(c[l][-1:].float(),vsw[l],vtw[l]).norm()) for l in BAND}
    for l in BAND:
        h=c[l][-1].float(); cos.append(float(dJs[l]@dPs[l])); cosJL.append(float(dJs[l]@dLs)); cosPL.append(float(dPs[l]@dLs))
        loadJ.append(float((h@dJs[l])/h.norm())); loadP.append(float(((h-grand[l])@dPs[l])/(h-grand[l]).norm()))   # probe is a centred mean difference: centre h the same way
    arms={"read J":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,dJs[l],-Nl[l])) for l in BAND},
          "read P":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,dPs[l],-Nl[l])) for l in BAND},
          "write J":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,dJt[l],Nl[l])) for l in BAND},
          "write P":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,dPt[l],Nl[l])) for l in BAND},
          "read L": {l:(lambda h,hc,q,l=l: push_clamp(h,hc,dLs,-Nl[l])) for l in BAND},
          "write L":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,dLt,Nl[l])) for l in BAND}}
    for name,fns in arms.items():
        with Intervene(fns,posn,ids) as hk: sc=score(ids,it["acurr"],Cai,"prefix",None,it["curr"],Ci,it["actry"])
        sc.update(item=it["ctry"],arm=name,r_true=sc["rank_true"],r_t=sc["rank_t"],ratio=hk.ratio()); rows.setdefault(name,[]).append(sc); flat.append(sc)
print(f"E7 | cos(d_J,d_P) median {np.median(cos):+.3f} [{np.percentile(cos,25):+.3f},{np.percentile(cos,75):+.3f}] | cos(d_J,d_L) {np.median(cosJL):+.3f} | cos(d_P,d_L) {np.median(cosPL):+.3f} | loading h.d/|h|: J {np.median(loadJ):+.3f}  P {np.median(loadP):+.3f}\n")
print("arm        true kept   med first-token rank(true)   target answered   med rank(target)   ratio")
out={"cos_JP":float(np.median(cos)),"cos_JL":float(np.median(cosJL)),"cos_PL":float(np.median(cosPL)),"loadJ":float(np.median(loadJ)),"loadP":float(np.median(loadP))}
for name in ("read J","read P","read L","write J","write P","write L"):
    r=rows[name]; k=sum(x["hit"] for x in r); n=len(r)
    kt=sum(x["kept"] for x in r)
    print(f"  {name:8s}   {kt:2d}/{n:2d}       {med([x['r_true'] for x in r]):8.0f}                  {k:2d}/{n:2d}            {med([x['r_t'] for x in r]):8.0f}        {med([x['ratio'] for x in r]):.3f}")
    out[name]=dict(kept=kt,rank_true=med([x['r_true'] for x in r]),k=k,n=n,rank_target=med([x['r_t'] for x in r]))
rows_csv("e7",flat); log("e7",out)

print("pre-registered reading rules for E7: ANALYSIS_PLAN.json")

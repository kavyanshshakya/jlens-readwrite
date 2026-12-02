# 14. E10  Is the answer carried inside the injected vector?
# Question : does v_target already contain the target's currency, so that the swap installs the answer directly?
# Static   : rank of the answer token in the lens and logit-lens readouts of v_target itself; cos(v_target, v_answer)
#            against cos(v_target, v_source); fraction of v_target lying in the span of the answer's lens vectors.
# Causal   : the swap with v_target orthogonalized against the answer's lens vectors (perp), and with only the
#            answer-aligned component (par), both norm-matched per site to the raw alpha=2 swap.
# Metric   : target currency answered; injected country said; Wilson interval; first-subtoken rank.
# Output   : results.json["e10"]; rows_e10.csv; figure fig_e10.png.
import numpy as np, torch, torch.nn.functional as F
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
static=[]; rows={}; flat=[]
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); posn=content_positions(ids,CAPP(it["cap"])); Ci,Cai=sid(it["curr"]),sid(it["acurr"])
    ans_alias=sorted({i for s in (it["acurr"],it["acurr"].lower()) for i in sid(s)})
    per_l=[]
    vs={}; vt={}; vperp={}; vpar={}
    for l in BAND:
        vs[l]=lensvec(l,sid(it["ctry"])); vt[l]=lensvec(l,sid(it["actry"]))
        A=torch.stack([lensvec(l,[i]) for i in ans_alias],1); Q,_=torch.linalg.qr(A)
        par=Q@(Q.T@vt[l]); vpar[l]=par; vperp[l]=vt[l]-par
        Ar=torch.stack([lensvec(l,[i]) for i in sid("banana")[:len(ans_alias)]],1); Qr_,_=torch.linalg.qr(Ar); par_r=Qr_@(Qr_.T@vt[l])
        lr=lens_readout(vt[l][None,:],l)[0]; ll=(vt[l].to(W_U.dtype)@W_U.T).float()
        per_l.append(dict(r_lens=rank_of(lr,Cai),r_logit=rank_of(ll,Cai),
                          cos_ans=float(F.cosine_similarity(vt[l],lensvec(l,Cai),dim=0)),
                          cos_src=float(F.cosine_similarity(vt[l],vs[l],dim=0)),
                          frac_par=float(par.norm()/(vt[l].norm()+1e-9)),frac_par_rand=float(par_r.norm()/(vt[l].norm()+1e-9))))
    s=dict(item=f"{it['ctry']}->{it['actry']}",**{k:med([x[k] for x in per_l]) for k in per_l[0]}); static.append(s)
    print(f"  {s['item']:22s} answer rank in lens(v_t)={s['r_lens']:6.0f}  in logit(v_t)={s['r_logit']:6.0f}  "
          f"cos(v_t,v_ans)={s['cos_ans']:+.3f}  cos(v_t,v_src)={s['cos_src']:+.3f}  |par|/|v_t|={s['frac_par']:.3f} (onto 'banana' variants: {s['frac_par_rand']:.3f})")
    # causal arms, all norm-matched per site to the raw alpha=2 swap
    def mk(kind):
        def per_layer(l):
            def fn(h,hc,q):                                     # every arm designed on the clean residual and clamped
                if kind=="raw": return swap_clamp(h,hc,vs[l],vt[l],2.0)
                N=swap_delta(hc,vs[l],vt[l],2.0).norm(dim=-1,keepdim=True)
                v=vperp[l] if kind=="perp" else vpar[l]
                d=swap_delta(hc,vs[l],v,2.0); return delta_clamp(h,hc,torch.stack([vs[l],v],1),N*d/(d.norm(dim=-1,keepdim=True)+1e-9))
            return fn
        return {l:per_layer(l) for l in BAND}
    for kind in ("raw","perp","par"):
        with Intervene(mk(kind),posn,ids) as hk: sc=score(ids,it["acurr"],Cai,"prefix",None,it["curr"],Ci,it["actry"])
        sc.update(item=it["ctry"],arm=kind,r_t=sc["rank_t"],ratio=hk.ratio()); rows.setdefault(kind,[]).append(sc); flat.append(sc)
print("\nE10 causal (alpha=2, norm-matched): target currency answered [Wilson95], injected country said, med rank(target)")
out={"static":static}
for kind,label in (("raw","raw swap"),("perp","v_t minus answer component"),("par","answer component only")):
    r=rows[kind]; k=sum(x["hit"] for x in r); n=len(r); lo,hi=wilson(k,n); sd=sum(x["said"] for x in r)
    print(f"  {label:28s} {k:2d}/{n:2d}={100*k/n:4.0f}% [{100*lo:3.0f},{100*hi:3.0f}]   said {sd:2d}/{n:2d}   rank {med([x['r_t'] for x in r]):6.0f}   ratio {med([x['ratio'] for x in r]):.3f}   overflowed {n_bad(r)}")
    out[kind]=dict(k=k,n=n,said=sd,rank=med([x['r_t'] for x in r]),overflowed=n_bad(r))
rows_csv("e10",flat); log("e10",out)

print("pre-registered reading rules for E10: ANALYSIS_PLAN.json")

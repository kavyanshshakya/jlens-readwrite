# 12. E8  The per-prompt gradient as the ceiling for saying a word
# Question : J^T u_t is an averaged first-order direction for raising token t. How close is it, on a given prompt, to
#            the actual gradient of that token's logit, and how much better does the actual gradient write?
# Design   : for each item, one backward pass gives g_l = d logit(target currency) / d h_l at the answer position for
#            every band layer. Report cos(g, d_J) and cos(g, d_L) for the target currency's lens and logit-lens
#            directions, and the loading of h on g. Then three write arms at the answer position at the same per-site
#            norm N as E3 and E7 (the alpha-1 swap norm at that site): add the target currency's lens direction; add the
#            target country's lens direction (E7's write J); add the per-prompt gradient direction.
# Metric   : target currency answered; cosines; realized/intended.
# Output   : results.json["e8"]; rows_e8.csv.
import numpy as np, torch, torch.nn.functional as F
assert "PROBE" in globals(), "run cell 10 (representation probes) first"
for p in hf.parameters(): p.requires_grad_(False)
_emb=None
for _p in ("model.embed_tokens","model.language_model.embed_tokens"):
    try:
        _o=hf
        for _q in _p.split("."): _o=getattr(_o,_q)
        _emb=_o; break
    except Exception: pass
assert _emb is not None
def answer_grads(ids,tok_ids):
    """{layer: gradient of max log-prob over tok_ids at the answer position w.r.t. the layer's residual}"""
    store={}; hs=[]
    hs.append(_emb.register_forward_hook(lambda m,i,o: o.requires_grad_(True)))
    for l in BAND:
        def hook(m,i,o,l=l):
            t=o[0] if isinstance(o,tuple) else o; t.retain_grad(); store[l]=t
        hs.append(dec[l].register_forward_hook(hook))
    try:
        with torch.enable_grad():
            lg=torch.log_softmax(hf(input_ids=ids,use_cache=False).logits[0,-1].float(),-1)
            loss=torch.stack([lg[i] for i in tok_ids]).max(); loss.backward()
        return {l:store[l].grad[0,-1].float().clone() for l in BAND}
    finally:
        for h in hs: h.remove()
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
cosJ=[]; cosL=[]; loadG=[]; rows={}; flat=[]
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); T=ids.shape[1]; Cai=sid(it["acurr"]); s,t=it["ctry"],it["actry"]
    G=answer_grads(ids,Cai); c=cache_all(ids,BAND)
    dG={l:F.normalize(G[l],dim=0) for l in BAND}
    dJc={l:lens_dir(l,Cai) for l in BAND}; dJt={l:lens_dir(l,sid(t)) for l in BAND}; dLc=F.normalize(uvec(Cai),dim=0)
    vsw={l:lensvec(l,sid(s)) for l in BAND}; vtw={l:lensvec(l,sid(t)) for l in BAND}
    Nl={l:float(swap_delta(c[l][-1:].float(),vsw[l],vtw[l]).norm()) for l in BAND}
    for l in BAND:
        h=c[l][-1].float(); cosJ.append(float(dG[l]@dJc[l])); cosL.append(float(dG[l]@dLc)); loadG.append(float((h@dG[l])/h.norm()))
    arms={"write J (target currency)":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,dJc[l],Nl[l])) for l in BAND},
          "write J (target country)": {l:(lambda h,hc,q,l=l: push_clamp(h,hc,dJt[l],Nl[l])) for l in BAND},
          "write gradient (ceiling)": {l:(lambda h,hc,q,l=l: push_clamp(h,hc,dG[l],Nl[l])) for l in BAND}}
    for name,fns in arms.items():
        with Intervene(fns,[T-1],ids) as hk: sc=score(ids,it["acurr"],Cai,"prefix",None,it["curr"],sid(it["curr"]),it["actry"])
        sc.update(item=it["ctry"],arm=name,ratio=hk.ratio()); rows.setdefault(name,[]).append(sc); flat.append(sc)
print(f"E8 | n={len(ITEMS)} | cos(grad, lens dir of the same token) median {np.median(cosJ):+.3f} [{np.percentile(cosJ,25):+.3f},{np.percentile(cosJ,75):+.3f}] | cos(grad, logit-lens dir) {np.median(cosL):+.3f} | loading h.g/|h| {np.median(loadG):+.3f}\n")
print("arm                          target currency answered   country said   realized/intended  overflowed")
out={"cos_grad_lens":float(np.median(cosJ)),"cos_grad_logitlens":float(np.median(cosL)),"load_grad":float(np.median(loadG))}
for name in arms:
    r=rows[name]; k=sum(x["hit"] for x in r); n=len(r); lo,hi=wilson(k,n); sd=sum(x["said"] for x in r)
    print(f"  {name:28s}  {k:2d}/{n:2d}={100*k/n:4.0f}% [{100*lo:3.0f},{100*hi:3.0f}]        {sd:2d}/{n:2d}         {med([x['ratio'] for x in r]):.3f}        {n_bad(r):2d}")
    out[name]=dict(k=k,n=n,said=sd,overflowed=n_bad(r))
rows_csv("e8",flat); log("e8",out)

print("pre-registered reading rules for E8: ANALYSIS_PLAN.json")

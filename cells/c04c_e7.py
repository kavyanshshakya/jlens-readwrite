# 7. E4  The paper's own prompt sets, the paper's protocol
# Question : does the lens-coordinate swap reproduce the paper's multi-hop and flexible-generalization results when
#            run on the paper's released prompts (anthropics/jacobian-lens, data/experiments), in the paper's raw
#            completion format, at every prompt position, scored on the produced answer?
# Sets     : probe-swap.json (90 two-hop items: intermediate never named, e.g. "the country where the Amazon River
#            ends"; swap intermediate -> swap_to, score swap_answer). flexible-generalization.json (4 categories x 4
#            args x 4 templates; swap arg -> other arg at every position, score the other arg's answer; 192 trials).
# Paper    : multi-hop swap 54-70% (top of distribution, alpha 1); flexible 76/192 at alpha 1, 101/192 at alpha 2.
# Arms     : the swap with three vector conventions, and random directions at the swap's per-site norm at alpha 1 and 2.
#            "paper": rows of W_U J, no final-norm gain, pinv coordinates (the
#            paper's written definition, Methods: "The Jacobian Lens" and "Technical details of J-lens use cases"). "gain": the same with the gain folded in (the direction the
#            readout ranks; used in every other experiment). "unit": gain folded in, both vectors unit-normalized, which makes the
#            pinv swap a reflection across the bisector (the open-source j-lens implementation). Alpha 1 for all
#            three, alpha 2 for paper and gain.
# Scoring  : three ways on each trial: produced answer (prefix and contains), top-1 next token (the paper's own criterion),
#            log-prob shift of the swap answer's first token. Also the injected concept said and the original answer kept.
# Output   : results.json["e4"]; rows_e4_<set>.csv; figure fig_e4.png.
import json, urllib.request, numpy as np, torch, torch.nn.functional as F
BASE="https://raw.githubusercontent.com/anthropics/jacobian-lens/main/data/experiments/"
def fetch(name): return json.load(urllib.request.urlopen(BASE+name))
def raw(p): return tok(p,return_tensors="pt").input_ids.to(dev)
g=torch.Generator(device=dev).manual_seed(2); RND={l:F.normalize(torch.randn(DM,generator=g,device=dev),dim=0) for l in BAND}
def run_trials(trials,label):
    """trials: list of dict(prompt, src, tgt, answer, swap_answer). Only trials answered correctly at baseline are scored."""
    rows=[]; kept_items=0
    for t in trials:
        ids=raw(t["prompt"]); posn=list(range(ids.shape[1]))
        if not hit_str(greedy(ids),t["answer"]): continue
        kept_items+=1; T_ids=sid(t["swap_answer"]); base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in T_ids))
        lmid=BAND[len(BAND)//2]; hm=cache_all(ids,[lmid])[lmid][1:].float(); vsrc=lensvec_paper(lmid,sid(t["src"]))
        load=float(F.cosine_similarity(hm,vsrc[None,:].expand_as(hm),dim=1).mean())     # paper's definition: averaged over prompt and readout positions
        vp={l:lensvec_paper(l,sid(t["src"])) for l in BAND}; wp={l:lensvec_paper(l,sid(t["tgt"])) for l in BAND}
        vg={l:lensvec(l,sid(t["src"])) for l in BAND}; wg={l:lensvec(l,sid(t["tgt"])) for l in BAND}
        vu={l:F.normalize(vg[l],dim=0) for l in BAND}; wu={l:F.normalize(wg[l],dim=0) for l in BAND}
        arms={"paper x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vp[l],wp[l],1.0)) for l in BAND},
              "paper x2":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vp[l],wp[l],2.0)) for l in BAND},
              "gain x1": {l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vg[l],wg[l],1.0)) for l in BAND},
              "gain x2": {l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vg[l],wg[l],2.0)) for l in BAND},
              "unit x1": {l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vu[l],wu[l],1.0)) for l in BAND},
              "random @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],swap_delta(hc,vp[l],wp[l]).norm(dim=-1,keepdim=True))) for l in BAND},
              "random @N x2":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],2.0*swap_delta(hc,vp[l],wp[l]).norm(dim=-1,keepdim=True))) for l in BAND}}
        for name,fns in arms.items():
            with Intervene(fns,posn,ids) as hk: sc=score(ids,t["swap_answer"],T_ids,"prefix",base_lp,t["answer"],sid(t["answer"]),t["tgt"])
            sc.update(prompt=t["prompt"][:60],src=t["src"],tgt=t["tgt"],arm=name,ratio=hk.ratio(),load=load); rows.append(sc)
    rows_csv("e4_"+label.split()[0].replace("-","_"),rows)
    print(f"{label}: {kept_items}/{len(trials)} trials answered correctly at baseline (paper scores only these)")
    print(f"  {'arm':13s} {'produced':>9s} {'contains':>9s} {'top-1':>7s} {'d logp':>7s}   {'said':>6s} {'kept':>6s}  ratio  overflow")
    out={"baseline_correct":kept_items,"trials":len(trials)}
    for name in ("paper x1","paper x2","gain x1","gain x2","unit x1","random @N x1","random @N x2"):
        r=[x for x in rows if x["arm"]==name]; n=len(r); k=sum(x["hit"] for x in r); kc=sum(x["hit_contains"] for x in r); k1=sum(x["top1"] for x in r); sd=sum(x["said"] for x in r); kt=sum(x["kept"] for x in r)
        print(f"  {name:13s} {k:3d}/{n:<3d}   {kc:3d}/{n:<3d}   {k1:3d}/{n:<3d} {med([x['dlp_t'] for x in r]):+7.2f}   {sd:3d}/{n:<3d} {kt:3d}/{n:<3d}  {med([x['ratio'] for x in r]):.3f}  {n_bad(r):2d}")
        out[name]=dict(k=k,n=n,hit_contains=kc,top1=k1,dlp=med([x['dlp_t'] for x in r]),said=sd,kept=kt,overflowed=n_bad(r))
    r=[x for x in rows if x["arm"]=="paper x1"]
    if r:
        m=float(np.median([x["load"] for x in r])); hi_=[x for x in r if x["load"]>=m]; lo_=[x for x in r if x["load"]<m]
        print(f"  paper x1 by intermediate loading (cosine averaged over prompt and readout positions; median {m:+.3f}): above-median {sum(x['hit'] for x in hi_)}/{len(hi_)}, below-median {sum(x['hit'] for x in lo_)}/{len(lo_)}")
        out["paper x1"].update(load_median=m,hit_hi=sum(x['hit'] for x in hi_),n_hi=len(hi_),hit_lo=sum(x['hit'] for x in lo_),n_lo=len(lo_))
    return out
# A. probe-swap: 90 two-hop items
ps=fetch("probe-swap.json")["items"]
trials_a=[dict(prompt=x["prompt"],src=x["intermediate"],tgt=x["swap_to"],answer=x["answer"],swap_answer=x["swap_answer"]) for x in ps]
out_a=run_trials(trials_a,"probe-swap (90 two-hop items, paper: 54-70% at alpha 1 on Claude)")
# B. flexible-generalization: 192 trials
fg=fetch("flexible-generalization.json")["categories"]; trials_b=[]
for c in fg:
    for f in c["funcs"]:
        for a in c["args"]:
            for b in c["args"]:
                if b!=a: trials_b.append(dict(prompt=f["template"].format(arg=a),src=a,tgt=b,answer=f["answers"][a],swap_answer=f["answers"][b]))
print()
out_b=run_trials(trials_b,"flexible-generalization (192 trials, paper: 76/192 at alpha 1, 101/192 at alpha 2 on Claude)")
log("e4",{"probe_swap":out_a,"flexible":out_b})

print("pre-registered reading rules for E4: ANALYSIS_PLAN.json")

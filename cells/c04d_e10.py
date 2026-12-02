# 8. E5  The same swap with the second public lens fit (Camila Blank's)
# Question : is the swap's behaviour a property of the lens fit? A second public fit exists for this model, the one
#            Camila Blank published at camilablank/workspace-lenses (target = the penultimate layer, first four tokens
#            skipped, n = 25 prompts from pile-10k), the recipe Nanda's review describes for its replication. The primary fit is
#            Neuronpedia's at the paper's scale (WikiText, n = 1000). Same items, same sites, same scorer, second lens.
# Design   : on the currency items (question tokens + answer position): the swap at alpha 1 and 2 and add-the-target at the
#            swap's norm, gain-folded convention, plus the paper-convention swap at alpha 1. On the paper's
#            probe-swap set (every position): paper-convention swap at alpha 1 and 2.
# Metric   : every trial scored three ways as in E3 (produced answer, top-1, log-prob shift); injected concept said;
#            true kept; realized/intended; overflowed (scored as failures).
# Output   : results.json["e5"]; rows_e5.csv; rows_e5_probe_swap.csv.
import json, urllib.request, torch, torch.nn.functional as F, numpy as np
from huggingface_hub import hf_hub_download
from jlens import JacobianLens
path2=hf_hub_download("camilablank/workspace-lenses","qwen3.6-27b/j-lens/lens.pt")
def load_jmats(path):
    """per-layer Jacobians from a lens file: the official JacobianLens save format, or the documented dict with J stacked
    by source layer. Returns ({layer: [DM,DM]} for band layers, provenance). Raises if neither format fits, or if a layer
    holds more than one matrix (a clustered fit has no single write direction without its cluster-assignment rule)."""
    try:
        L_=JacobianLens.load(path); return {l:L_.jacobians[l].to(dev) for l in L_.source_layers if l in BAND},{"format":"JacobianLens"}
    except Exception as e_off:
        d_=torch.load(path,map_location="cpu",weights_only=False)
        print("  lens keys:",list(d_.keys()) if isinstance(d_,dict) else type(d_))
        J_=d_["J"]; src_=[int(x) for x in d_["source_layers"]]; prov_=dict(d_.get("provenance",{}))
        print("  lens J:",tuple(J_.shape),J_.dtype,"| source_layers:",src_[:5],"...",src_[-3:],"| d_model:",d_.get("d_model"),"| n_prompts:",d_.get("n_prompts"))
        assert int(d_["d_model"])==DM
        if J_.dim()!=3: raise ValueError(f"J has shape {tuple(J_.shape)}: not one [d,d] matrix per layer (clustered fit?); official loader said {e_off!r:.120}")
        if J_.shape[0]==len(src_):  return {l:J_[i].to(dev) for i,l in enumerate(src_) if l in BAND},prov_
        if J_.shape[0]>max(src_):   return {l:J_[l].to(dev) for l in src_ if l in BAND},prov_
        raise ValueError("cannot align J rows with source_layers")
JMAT2=None; prov2={}
try: JMAT2,prov2=load_jmats(path2)
except Exception as e6: print("E5 skipped: could not load the second lens:",repr(e6)[:300])
if JMAT2 is not None and any(l not in JMAT2 for l in BAND):
    print("E5 skipped: the second lens lacks band layers",[l for l in BAND if l not in JMAT2]); JMAT2=None
if JMAT2 is not None:
    Jt=next(iter(JMAT2.values())); assert tuple(Jt.shape)==(DM,DM), f"unexpected Jacobian shape {tuple(Jt.shape)}"
    print("lens 2 provenance:",{k:(str(v)[:60]) for k,v in prov2.items()} if prov2 else "none embedded")
if JMAT2 is not None:
    def lv2(l,ids):  return JMAT2[l].float().T@(GAMMA*uvec(ids))
    def lv2p(l,ids): return JMAT2[l].float().T@uvec(ids)
    RESULTS["meta"]["lens2"]=dict(repo="camilablank/workspace-lenses",file="qwen3.6-27b/j-lens/lens.pt",**{k:(v if isinstance(v,(int,float,str)) or v is None else str(v)) for k,v in prov2.items()})
    PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
    rows={}; flat=[]
    for it in ITEMS:
        ids=encode(CAPP(it["cap"])); posn=content_positions(ids,CAPP(it["cap"])); Cai=sid(it["acurr"])
        base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in Cai))
        vs={l:lv2(l,sid(it["ctry"])) for l in BAND}; vt={l:lv2(l,sid(it["actry"])) for l in BAND}
        vsp={l:lv2p(l,sid(it["ctry"])) for l in BAND}; vtp={l:lv2p(l,sid(it["actry"])) for l in BAND}
        arms={"swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},
              "swap x2":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],2.0)) for l in BAND},
              "add target @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND},
              "paper-convention swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vsp[l],vtp[l],1.0)) for l in BAND}}
        for name,fns in arms.items():
            with Intervene(fns,posn,ids) as hk: sc=score(ids,it["acurr"],Cai,"prefix",base_lp,it["curr"],sid(it["curr"]),it["actry"])
            sc.update(item=it["ctry"],arm=name,ratio=hk.ratio()); rows.setdefault(name,[]).append(sc); flat.append(sc)
    rows_csv("e5",flat)
    print(f"\nE5 | currency items, n={len(ITEMS)} | Camila Blank's lens")
    print("  arm                        target answered [Wilson95]   top-1   d logp   country said   true kept   realized/intended  overflowed")
    out={"our_items":{}}
    for name in arms:
        r=rows[name]; k=sum(x["hit"] for x in r); n=len(r); lo,hi=wilson(k,n); sd=sum(x["said"] for x in r); kt=sum(x["kept"] for x in r)
        k1=sum(x["top1"] for x in r)
        print(f"  {name:26s}  {k:2d}/{n:2d}={100*k/n:4.0f}% [{100*lo:3.0f},{100*hi:3.0f}]   {k1:2d}/{n:2d}  {med([x['dlp_t'] for x in r]):+6.2f}      {sd:2d}/{n:2d}        {kt:2d}/{n:2d}       {med([x['ratio'] for x in r]):.3f}        {n_bad(r):2d}")
        out["our_items"][name]=dict(k=k,n=n,top1=k1,dlp=med([x['dlp_t'] for x in r]),said=sd,kept=kt,overflowed=n_bad(r))
    # the paper's probe-swap set, the paper's protocol, Camila Blank's lens
    ps=json.load(urllib.request.urlopen("https://raw.githubusercontent.com/anthropics/jacobian-lens/main/data/experiments/probe-swap.json"))["items"]
    rows2={}; kept_items=0; flat2=[]
    for x in ps:
        ids=tok(x["prompt"],return_tensors="pt").input_ids.to(dev); posn=list(range(ids.shape[1]))
        g0,lg0=greedy_with_logits(ids)
        if not hit_str(g0,x["answer"]): continue
        kept_items+=1; S_ids=sid(x["swap_answer"]); base_lp=float(max(torch.log_softmax(lg0,-1)[i] for i in S_ids))
        vp={l:lv2p(l,sid(x["intermediate"])) for l in BAND}; wp={l:lv2p(l,sid(x["swap_to"])) for l in BAND}
        g_=torch.Generator(device=dev).manual_seed(2); RND2={l:F.normalize(torch.randn(DM,generator=g_,device=dev),dim=0) for l in BAND}
        for a in (1.0,2.0):
            with Intervene({l:(lambda h,hc,q,l=l,a=a: swap_clamp(h,hc,vp[l],wp[l],a)) for l in BAND},posn,ids) as hk: sc=score(ids,x["swap_answer"],S_ids,"prefix",base_lp,x["answer"],sid(x["answer"]),x["swap_to"])
            sc.update(item=x["intermediate"],arm=f"paper x{a:.0f}",ratio=hk.ratio()); rows2.setdefault(f"paper x{a:.0f}",[]).append(sc); flat2.append(sc)
        with Intervene({l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND2[l],swap_delta(hc,vp[l],wp[l]).norm(dim=-1,keepdim=True))) for l in BAND},posn,ids) as hk: sc=score(ids,x["swap_answer"],S_ids,"prefix",base_lp,x["answer"],sid(x["answer"]),x["swap_to"])
        sc.update(item=x["intermediate"],arm="random @N x1",ratio=hk.ratio()); rows2.setdefault("random @N x1",[]).append(sc); flat2.append(sc)
    rows_csv("e5_probe_swap",flat2)
    print(f"\nE5 | probe-swap (paper's items), {kept_items}/{len(ps)} correct at baseline | Camila Blank's lens")
    print("  arm        swap answer [Wilson95]   injected concept said   original kept   realized/intended  overflowed")
    out["probe_swap"]={"baseline_correct":kept_items}
    for name in ("paper x1","paper x2","random @N x1"):
        r=rows2[name]; k=sum(x["hit"] for x in r); n=len(r); lo,hi=wilson(k,n); sd=sum(x["said"] for x in r); kt=sum(x["kept"] for x in r)
        print(f"  {name:9s}  {k:3d}/{n:3d}={100*k/max(n,1):4.0f}% [{100*lo:3.0f},{100*hi:3.0f}]        {sd:3d}/{n:3d}            {kt:3d}/{n:3d}         {med([x['ratio'] for x in r]):.3f}        {n_bad(r):2d}")
        out["probe_swap"][name]=dict(k=k,n=n,said=sd,kept=kt,overflowed=n_bad(r))
    log("e5",out)


print("pre-registered reading rules for E5: ANALYSIS_PLAN.json")

# E5b  The J++ lens (Ayonrinde and Lindsey, Transformer Circuits, Oct 2026) on the same items, if a fit for this model is
#      published as one matrix per layer. Candidates are searched, not assumed: Neuronpedia's repository (any .pt under a
#      folder naming this model and "jpp"), then koayon/jpp-lenses. Arms as E5 plus a random direction at the swap's norm.
#      If no file loads, or the fit is clustered (several Jacobians per layer), the arm is skipped and the file's keys and
#      shapes are printed, so the loader can be extended to its format before any J++ number is reported. The file is
#      assumed to follow the official transport convention (residual -> final-layer basis, read through the final norm
#      and unembedding); a readout check at the peak layer compares it with the primary lens before the write arms.
from huggingface_hub import list_repo_files
JMAT3=None; jpp_src=None
cands=[]
try: cands+=[("neuronpedia/jacobian-lens",f) for f in list_repo_files("neuronpedia/jacobian-lens") if "qwen3.6-27b" in f.lower() and "jpp" in f.lower() and f.endswith(".pt")]
except Exception as e: print("  could not list neuronpedia/jacobian-lens:",repr(e)[:120])
cands+=[("koayon/jpp-lenses","qwen3.6-27b/lens.pt")]
for repo,f in cands:
    try:
        print(f"E5b trying {repo}/{f}"); JMAT3,prov3=load_jmats(hf_hub_download(repo,f)); jpp_src=f"{repo}/{f}"
        if any(l not in JMAT3 for l in BAND): print("  lacks band layers",[l for l in BAND if l not in JMAT3]); JMAT3=None; continue
        break
    except Exception as e: print("  not usable:",repr(e)[:300]); JMAT3=None
if JMAT3 is None: print("E5b skipped: no single-matrix J++ fit for this model was found; nothing about J++ is reported")
else:
    RESULTS["meta"]["lens_jpp"]=dict(source=jpp_src,**{k:(v if isinstance(v,(int,float,str)) or v is None else str(v)) for k,v in prov3.items()})
    lv3=lambda l,ids: JMAT3[l].float().T@(GAMMA*uvec(ids))
    def readout3(h,l):                                        # same transport and readout as lens_readout, with the J++ matrices
        z=h.float()@JMAT3[l].float().T
        if _norm is not None: z=_norm(z.to(_norm.weight.dtype))
        return _cap((z.to(W_U.dtype)@W_U.T).float())
    PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]; hit3=hit1=0
    for it in ITEMS:                                          # sanity: does this file read the intermediate under our readout convention?
        ids=encode(CAPP(it["cap"])); hp=cache_all(ids,[PEAK_LAYER])[PEAK_LAYER][-1:]; I=set(sid(it["ctry"]))
        hit3+=int(bool(set(readout3(hp,PEAK_LAYER)[0].topk(5).indices.tolist())&I)); hit1+=int(bool(set(lens_readout(hp,PEAK_LAYER)[0].topk(5).indices.tolist())&I))
    print(f"E5b readout check at L{PEAK_LAYER}, answer position: intermediate in top-5 for J++ {hit3}/{len(ITEMS)}, primary J-lens {hit1}/{len(ITEMS)}"
          " (if J++ is far below the J-lens here, the file's convention differs from ours: do not read the write arms)")
    g3=torch.Generator(device=dev).manual_seed(3); RND3={l:F.normalize(torch.randn(DM,generator=g3,device=dev),dim=0) for l in BAND}
    PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]; rows3={}; flat3=[]
    for it in ITEMS:
        ids=encode(CAPP(it["cap"])); posn=content_positions(ids,CAPP(it["cap"])); Cai=sid(it["acurr"])
        base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in Cai))
        vs={l:lv3(l,sid(it["ctry"])) for l in BAND}; vt={l:lv3(l,sid(it["actry"])) for l in BAND}
        N3=lambda l,hc: swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True)
        arms={"J++ swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},
              "J++ swap x2":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],2.0)) for l in BAND},
              "J++ add target @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],N3(l,hc))) for l in BAND},
              "random @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND3[l],N3(l,hc))) for l in BAND}}
        for name,fns in arms.items():
            with Intervene(fns,posn,ids) as hk: sc=score(ids,it["acurr"],Cai,"prefix",base_lp,it["curr"],sid(it["curr"]),it["actry"])
            sc.update(item=it["ctry"],arm=name,ratio=hk.ratio()); rows3.setdefault(name,[]).append(sc); flat3.append(sc)
    rows_csv("e5_jpp",flat3)
    print(f"\nE5b | currency items, n={len(ITEMS)} | J++ lens {jpp_src} | compare with E3 currency 'swap x1' (primary J-lens, same items and sites)")
    print("  arm                        target answered [Wilson95]   top-1   d logp   country said   true kept   realized/intended  overflowed")
    out_jpp={}
    for name in arms:
        r=rows3[name]; k=sum(x["hit"] for x in r); n=len(r); lo,hi=wilson(k,n); k1=sum(x["top1"] for x in r); sd=sum(x["said"] for x in r); kt=sum(x["kept"] for x in r)
        print(f"  {name:26s}  {k:2d}/{n:2d}={100*k/n:4.0f}% [{100*lo:3.0f},{100*hi:3.0f}]   {k1:2d}/{n:2d}  {med([x['dlp_t'] for x in r]):+6.2f}      {sd:2d}/{n:2d}        {kt:2d}/{n:2d}       {med([x['ratio'] for x in r]):.3f}        {n_bad(r):2d}")
        out_jpp[name]=dict(k=k,n=n,top1=k1,dlp=med([x['dlp_t'] for x in r]),said=sd,kept=kt,overflowed=n_bad(r))
    log("e5_jpp",dict(source=jpp_src,readout_top5_jpp=hit3,readout_top5_jlens=hit1,n=len(ITEMS),**out_jpp))
import gc; JMAT2=JMAT3=None; gc.collect(); torch.cuda.empty_cache()     # free the second and J++ lenses before the gradient cells (E8, E9)

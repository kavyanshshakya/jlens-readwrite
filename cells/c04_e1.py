# 6. E3  What a lens write does, at matched strength, on four tasks
# Question : the paper's causal evidence for J-space is a coordinate swap: replace the intermediate's lens coordinate
#            with another concept's and see whether the answer follows. Is that effect specific to the lens direction, and
#            when the answer moves, what does the model produce?
# Design   : for every item and every layer in the band, one reference norm N per site = the norm of the alpha-1 swap
#            delta on the clean residual there. Every arm is a clamp: at each band layer it holds one coordinate (or the
#            swap's two) at its clean value plus a fixed offset, so the displacement from the clean run is the same at
#            every layer and the same across arms, instead of compounding layer by layer. Arms at that norm: remove the source along its lens direction; add the target along its lens
#            direction; the paper's swap; a random direction; an unrelated concept ("banana"); a random vocabulary
#            token's lens direction drawn fresh per item (so "unrelated" is not one word's quirk); and the natural
#            single-vector ablation for scale; and a random direction scaled by bisection until its answer-position KL
#            from the clean run matches the alpha-1 swap's (a disturbance-matched control: the L2-matched random direction
#            shows the effect is not "any push of that size", this one shows it is not "any push that disturbs the
#            output that much"). Swap and add are also swept over alpha = 0.5, 1, 1.5, 2, 3 to give dose curves. Loading is
#            the cosine of the residual to the source's lens direction, averaged over the intervention sites (question
#            tokens and answer position); the paper averages over the argument and readout positions, a subset.
#            Depth of the write: the swap at alpha 1 and 2 at the single peak layer from PIN, and at alpha 1 over the five
#            source layers centred on it, each with a random direction at the same norm and sites, beside the band-wide
#            clamp. One-hop control: the same swap, add and random arms on a one-hop question that names the
#            intermediate ("what is the currency of Italy?"), on the items whose one-hop question is answered correctly
#            unedited; if the swap moves the one-hop answer but not the two-hop one, the lens write can steer the second
#            hop's lookup and what fails is replacing an unspoken intermediate.
# Scoring  : every trial three ways on the same forward pass: produced answer (four greedy tokens; prefix match, and a
#            "contains" match that catches "bulgarian lev"), top-1 next token (the paper's criterion), and the log-prob
#            shift of the target's first token (the replication's criterion). Also: true answer kept, injected concept said.
# Output   : results.json["e3"][task]; rows_e3_<task>.csv; figures 1 and 2.
import numpy as np, torch, torch.nn.functional as F
ALPHAS=CONFIG["dose_alphas"]; UNREL=sid(CONFIG["unrelated_word"])
def onehop_template(task):
    """the one-hop version of the screened template: the intermediate is named in place of the cue's description."""
    t=pin[task]["template"]
    if task=="arith": return t.replace("{expr}","{x} * {c}")
    r=(t.replace("the element with atomic number {n}","{x}") if task=="symbol" else t.replace("{ctx}","The currency of {x}") if task=="alias"
       else t.replace("the country whose capital is {cap}","{x}"))
    assert "{x}" in r, f"no one-hop form for the {task} template {t!r}"
    return r
ONEHOP={task:onehop_template(task) for task in ITEMS_BY_TASK}        # one-hop versions in each task's screened format: the intermediate is named
g=torch.Generator(device=dev).manual_seed(0); RND={l:F.normalize(torch.randn(DM,generator=g,device=dev),dim=0) for l in sorted(set(BAND)|set(WIN)|set(WIN2))}
g2=torch.Generator(device=dev).manual_seed(1); RND2={l:F.normalize(torch.randn(DM,generator=g2,device=dev),dim=0) for l in BAND}
ALL=sorted(set(BAND)|set(BAND_WS)|set(WIN)|set(WIN2))
@torch.no_grad()
def kl_from_clean(ids,posn,fns,clean_lp):
    with Intervene(fns,posn,ids): lp=torch.log_softmax(logits_last(ids),-1)
    return float((clean_lp.exp()*(clean_lp-lp)).sum())
def kl_matched_scale(ids,posn,vs,vt,clean_lp,direction,lo=0.5,hi=64.0,iters=7):
    """scale s (in swap-norm units) of a fixed direction whose KL from clean matches the alpha-1 swap's, by bisection on log s."""
    N=lambda l,hc: swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True)
    target=kl_from_clean(ids,posn,{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},clean_lp)
    mk=lambda s:{l:(lambda h,hc,q,l=l,s=s: push_clamp(h,hc,direction[l],s*N(l,hc))) for l in BAND}
    if kl_from_clean(ids,posn,mk(hi),clean_lp)<target: return hi,target                # even 64x the swap norm disturbs less: report the cap
    a,b=np.log(lo),np.log(hi)
    for _ in range(iters):
        m=0.5*(a+b); (a,b)=(m,b) if kl_from_clean(ids,posn,mk(float(np.exp(m))),clean_lp)<target else (a,m)
    return float(np.exp(0.5*(a+b))),target
def arms_for(src,tgt,rtok):
    vs={l:lensvec(l,src) for l in ALL}; vt={l:lensvec(l,tgt) for l in ALL}; ve={l:lensvec(l,UNREL) for l in BAND}; vr={l:lensvec(l,[rtok]) for l in BAND}
    u=lambda v:F.normalize(v,dim=0); N=lambda l,hc: swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True)   # norm from the clean residual
    A={}
    for a in ALPHAS:
        A[f"swap x{a:g}"]={l:(lambda h,hc,q,l=l,a=a: swap_clamp(h,hc,vs[l],vt[l],a)) for l in BAND}
        A[f"add target @N x{a:g}"]={l:(lambda h,hc,q,l=l,a=a: push_clamp(h,hc,vt[l],a*N(l,hc))) for l in BAND}
    for a in (1.0,2.0):
        A[f"ablate source natural x{a:g}"]={l:(lambda h,hc,q,l=l,a=a: push_clamp(h,hc,vs[l],-a*(hc@u(vs[l]))[:,None])) for l in BAND}
        A[f"remove source @N x{a:g}"]={l:(lambda h,hc,q,l=l,a=a: push_clamp(h,hc,vs[l],-a*N(l,hc))) for l in BAND}
        A[f"random @N x{a:g}"]={l:(lambda h,hc,q,l=l,a=a: push_clamp(h,hc,RND[l],a*N(l,hc))) for l in BAND}
        A[f"unrelated @N x{a:g}"]={l:(lambda h,hc,q,l=l,a=a: push_clamp(h,hc,ve[l],a*N(l,hc))) for l in BAND}
    A["random token @N x1"]={l:(lambda h,hc,q,l=l: push_clamp(h,hc,vr[l],N(l,hc))) for l in BAND}
    A["random @N x1 (seed 2)"]={l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND2[l],N(l,hc))) for l in BAND}
    A["swap x1 (unit convention)"]={l:(lambda h,hc,q,l=l: swap_clamp(h,hc,u(vs[l]),u(vt[l]),1.0)) for l in BAND}      # equal-magnitude projection exchange (paper 3.1)
    if BAND_WS: A["swap x1 (data band)"]={l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND_WS}   # sensitivity to the band choice
    for a in (1.0,2.0):
        A[f"swap x{a:g} (single layer)"]={PEAK_LAYER:(lambda h,hc,q,l=PEAK_LAYER,a=a: swap_clamp(h,hc,vs[l],vt[l],a))}
    A["random @N x1 (single layer)"]={PEAK_LAYER:(lambda h,hc,q,l=PEAK_LAYER: push_clamp(h,hc,RND[l],N(l,hc)))}
    A["swap x1 (5-layer window)"]={l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in WIN}
    A["random @N x1 (5-layer window)"]={l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],N(l,hc))) for l in WIN}
    if WIN2:
        A["swap x1 (5-layer window 2)"]={l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in WIN2}
        A["random @N x1 (5-layer window 2)"]={l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],N(l,hc))) for l in WIN2}
    return A,vs,vt
out={}
for task,items in ITEMS_BY_TASK.items():
    PROMPT_MODE,capp=CAPP_BY_TASK[task]; mm=TASKS[task]; rows=[]; base_rows=[]
    for it in items:
        ids=encode(capp(it["cue"])); posn=item_sites(it,ids,capp(it["cue"]))
        T_ids,A_ids=sid(it["alt_ans"]),sid(it["ans"]); g0,lg0=greedy_with_logits(ids); lp0=torch.log_softmax(lg0,-1); base_lp=float(max(lp0[i] for i in T_ids))
        base_rows.append(dict(item=it["inter"],cue=it["cue"],answer=it["ans"],target=it["alt_inter"],target_answer=it["alt_ans"],clean_answer=g0.replace("\n"," ")[:40],
                              clean_top5="|".join(tok.decode([t]) for t in lg0.topk(5).indices.tolist()),lp_target_clean=base_lp,rank_target_clean=rank_of(lg0,T_ids)))
        clean_lp=torch.log_softmax(lg0,-1)
        lmid=BAND[len(BAND)//2]; hm=cache_all(ids,[lmid])[lmid][posn].float()
        rtok=int(torch.randint(W_U.shape[0],(1,),generator=g,device=dev).item())
        while rtok in set(sid(it["inter"]))|set(sid(it["alt_inter"]))|set(T_ids)|set(A_ids): rtok=int(torch.randint(W_U.shape[0],(1,),generator=g,device=dev).item())
        A,vs,vt=arms_for(sid(it["inter"]),sid(it["alt_inter"]),rtok)
        s_kl,kl_swap=kl_matched_scale(ids,posn,vs,vt,clean_lp,RND)
        A["random @KL-matched"]={l:(lambda h,hc,q,l=l,s=s_kl: push_clamp(h,hc,RND[l],s*swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND}
        nrel=float((swap_delta(hm,vs[lmid],vt[lmid]).norm(dim=-1)/hm.norm(dim=-1)).median()); load=float(F.cosine_similarity(hm,vs[lmid][None,:].expand_as(hm),dim=1).mean())   # paper's definition: averaged over argument and readout positions
        for name,fns in A.items():
            with Intervene(fns,posn,ids) as hk: sc=score(ids,it["alt_ans"],T_ids,mm,base_lp,it["ans"],A_ids,it["alt_inter"])
            sc.update(item=it["inter"],target=it["alt_inter"],arm=name,ratio=hk.ratio(),nrel=nrel,load=load,kl_swap_x1=kl_swap,kl_scale=(s_kl if name=="random @KL-matched" else float("nan"))); rows.append(sc)
    rows_csv(f"e3_{task}",rows); rows_csv(f"baseline_{task}",base_rows); out[task]={}
    single=[it["inter"] for it in items if it.get("inter_ntok")==1]
    print(f"\nE3 | {task} | n={len(items)} ({len(single)} single-token intermediates) | band {BAND[0]}-{BAND[-1]} | median N/|h| {med([r['nrel'] for r in rows if r['arm']=='swap x1']):.3f} | median source loading (cosine over sites) {med([r['load'] for r in rows if r['arm']=='swap x1']):+.3f}")
    print(f"  {'arm':28s} {'produced':>9s} {'contains':>9s} {'top-1':>7s} {'d logp':>7s}   {'kept':>6s} {'said':>6s}  ratio  overflow")
    for name in A:
        r=[x for x in rows if x["arm"]==name]; n=len(r)
        k=sum(x["hit"] for x in r); kc=sum(x["hit_contains"] for x in r); k1=sum(x["top1"] for x in r); kt=sum(x["kept"] for x in r); sd=sum(x["said"] for x in r)
        print(f"  {name:28s} {k:3d}/{n:<3d}   {kc:3d}/{n:<3d}   {k1:3d}/{n:<3d} {med([x['dlp_t'] for x in r]):+7.2f}   {kt:3d}/{n:<3d} {sd:3d}/{n:<3d}  {med([x['ratio'] for x in r]):.3f}  {n_bad(r):2d}")
        rs=[x for x in r if x["item"] in single]
        out[task][name]=dict(n=n,hit=k,hit_contains=kc,top1=k1,dlp=med([x['dlp_t'] for x in r]),kept=kt,said=sd,overflowed=n_bad(r),
                             single_token=dict(n=len(rs),hit=sum(x["hit"] for x in rs),said=sum(x["said"] for x in rs),kept=sum(x["kept"] for x in rs)))
    out[task]["nrel_median"]=med([r['nrel'] for r in rows if r['arm']=='swap x1']); out[task]["load_median"]=med([r['load'] for r in rows if r['arm']=='swap x1'])
    out[task]["kl_swap_x1_median"]=med([r['kl_swap_x1'] for r in rows if r['arm']=='swap x1']); out[task]["kl_matched_scale_median"]=med([r['kl_scale'] for r in rows if r['arm']=='random @KL-matched'])
    print(f"  KL of the alpha-1 swap from clean, median {out[task]['kl_swap_x1_median']:.3f} nats; a random direction needs {out[task]['kl_matched_scale_median']:.1f}x the swap norm to match it")
    # one-hop control: the intermediate is named in the question, so the swap acts on a spoken entity
    oh_rows=[]; oh_ok=0
    for it in items:
        q=ONEHOP[task].format(x=it["inter"],c=it.get("c","")); ids=encode(q); posn=content_positions(ids,q)
        T_ids,A_ids=sid(it["alt_ans"]),sid(it["ans"]); g0,lg0=greedy_with_logits(ids)
        if not hit_str(g0,it["ans"],mm): continue
        oh_ok+=1; base_lp=float(max(torch.log_softmax(lg0,-1)[i] for i in T_ids))
        vs={l:lensvec(l,sid(it["inter"])) for l in BAND}; vt={l:lensvec(l,sid(it["alt_inter"])) for l in BAND}
        N=lambda l,hc: swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True)
        OH={"swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},
            "swap x2":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],2.0)) for l in BAND},
            "add target @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],N(l,hc))) for l in BAND},
            "random @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],N(l,hc))) for l in BAND}}
        for name,fns in OH.items():
            with Intervene(fns,posn,ids) as hk: sc=score(ids,it["alt_ans"],T_ids,mm,base_lp,it["ans"],A_ids,it["alt_inter"])
            sc.update(item=it["inter"],target=it["alt_inter"],arm=name,ratio=hk.ratio()); oh_rows.append(sc)
    rows_csv(f"e3_onehop_{task}",oh_rows); out[task]["one-hop"]={"baseline_correct":oh_ok,"n_items":len(items)}
    print(f"  one-hop control ({ONEHOP[task][:48]!r}...): {oh_ok}/{len(items)} answered correctly unedited")
    for name in ("swap x1","swap x2","add target @N x1","random @N x1"):
        r=[x for x in oh_rows if x["arm"]==name]; n=len(r)
        if not n: continue
        k=sum(x["hit"] for x in r); k1=sum(x["top1"] for x in r); kt=sum(x["kept"] for x in r)
        print(f"    {name:26s} {k:3d}/{n:<3d} produced  {k1:3d}/{n:<3d} top-1  d logp {med([x['dlp_t'] for x in r]):+6.2f}  kept {kt:3d}/{n:<3d}  ratio {med([x['ratio'] for x in r]):.3f}  overflow {n_bad(r)}")
        out[task]["one-hop"][name]=dict(n=n,hit=k,top1=k1,dlp=med([x['dlp_t'] for x in r]),kept=kt,overflowed=n_bad(r))
# format check (pre-registered): the language task in the other prompt format, on nearly the same items, with the core arms
if LANG_ALT:
    PROMPT_MODE,capp_r,items_r=LANG_ALT; fr=[]
    for it in items_r:
        ids=encode(capp_r(it["cue"])); posn=content_positions(ids,capp_r(it["cue"]))
        T_ids,A_ids=sid(it["alt_ans"]),sid(it["ans"]); g0,lg0=greedy_with_logits(ids); base_lp=float(max(torch.log_softmax(lg0,-1)[i] for i in T_ids))
        vs={l:lensvec(l,sid(it["inter"])) for l in BAND}; vt={l:lensvec(l,sid(it["alt_inter"])) for l in BAND}
        N=lambda l,hc: swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True)
        FR={"swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},
            "swap x2":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],2.0)) for l in BAND},
            "add target @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],N(l,hc))) for l in BAND},
            "random @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],N(l,hc))) for l in BAND}}
        for name,fns in FR.items():
            with Intervene(fns,posn,ids) as hk: sc=score(ids,it["alt_ans"],T_ids,TASKS["language"],base_lp,it["ans"],A_ids,it["alt_inter"])
            sc.update(item=it["inter"],target=it["alt_inter"],arm=name,ratio=hk.ratio()); fr.append(sc)
    rows_csv("e3_language_format_check",fr); fo={"mode":LANG_ALT[0],"n_items":len(items_r)}
    print(f"\nE3 format check | language in {LANG_ALT[0]} format | n={len(items_r)} | band {BAND[0]}-{BAND[-1]} ({pin['language']['mode']}-format language above)")
    for name in ("swap x1","swap x2","add target @N x1","random @N x1"):
        r=[x for x in fr if x["arm"]==name]; n=len(r); k=sum(x["hit"] for x in r); k1=sum(x["top1"] for x in r); kt=sum(x["kept"] for x in r); sd=sum(x["said"] for x in r)
        print(f"    {name:26s} {k:3d}/{n:<3d} produced  {k1:3d}/{n:<3d} top-1  d logp {med([x['dlp_t'] for x in r]):+6.2f}  kept {kt:3d}/{n:<3d}  said {sd:3d}/{n:<3d}  ratio {med([x['ratio'] for x in r]):.3f}  overflow {n_bad(r)}")
        fo[name]=dict(n=n,hit=k,top1=k1,dlp=med([x['dlp_t'] for x in r]),kept=kt,said=sd,overflowed=n_bad(r))
    log("e3_language_format_check",fo); PROMPT_MODE=CAPP_BY_TASK["currency"][0]
log("e3",out)
print("\nrows_e3_<task>.csv hold every item and arm. Figures 1 and 2 draw the dose curves and the matched-norm arms.")

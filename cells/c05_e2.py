# 9. E6  One vector versus the sparse frame
# Question : is single-vector ablation inert because the concept is spread over several lens vectors?
#            (the paper's causal ablation, in its J-space ablation section, removes the top-k J-space directions per position)
# Design   : question tokens + answer position, one band. (1) the intermediate's single lens vector (mean over its
#            token variants, as everywhere else); (1v) the span of its variants; (2) plus its aliases (country,
#            capital, demonym, lowercase); (3) top-k lens tokens per position, excluding the clean output
#            top-10 at that position, k = 1 and 10; (4) a random k-dimensional subspace, norm-matched to (3) per site
#            (displacement along it equals the J-space removal norm on the clean residual), three seeds; (5) an unrelated
#            J-space control: the lens atoms of k random vocabulary tokens per position, three seeds, so the control has
#            the J-space structure of (3) without its selection; run twice, at its natural projection norm and
#            norm-matched to (3) (displacement along the unrelated subspace's projection equals the top-k removal norm).
#            Severity is reported for every arm as the KL of the next-token distribution from clean.
#            Selection is batched: one lens readout per layer for all sites, topk under the exclusion mask, one matmul
#            for all selected atoms, batched QR. The intervention sets the coordinates in span(Q) to zero at each site
#            (idempotent, so repeated application across the band is a clamp, as in every other cell).
# Scoring  : true answer still produced, its top-1 status, its log-prob shift, and the rank of its first token.
# Output   : results.json["e6"]; rows_e6.csv; figure fig_e6.png.
import numpy as np, torch, torch.nn.functional as F
KS=CONFIG["ablation_ks"]; EXCL_TOP=CONFIG["exclude_top"]; SEEDS=(1,2,3); VOC=int(W_U.shape[0])
gens={sd:torch.Generator(device=dev).manual_seed(sd) for sd in SEEDS}
def atoms(l,ids_list):
    """rows are J^T(gamma u_t) for the given token ids, in one matmul."""
    u=W_U[torch.tensor(ids_list,device=dev)].float()*GAMMA; return u@JMAT[l].float()
def proj_fns(Q,pos_index):          # Q: {l: [n_pos,d,k]} -> hook fns removing Q Q^T h at each site
    def mk(l):
        def fn(h,hc,q):
            Ql=Q[l][torch.tensor([pos_index[int(p)] for p in q.tolist()],device=dev)]
            return -torch.einsum('ndk,nk->nd',Ql,torch.einsum('ndk,nd->nk',Ql,h))
        return fn
    return {l:mk(l) for l in Q}
def rand_fns(Q,Qr,pos_index):       # random k-subspace removal, scaled to the J-space removal norm at the same site
    def mk(l):
        def fn(h,hc,q):              # direction and norm from the clean residual; coordinate along it clamped to clean - nj
            idx=torch.tensor([pos_index[int(p)] for p in q.tolist()],device=dev); Ql=Q[l][idx]; Qrl=Qr[l][idx]
            nj=torch.einsum('ndk,nd->nk',Ql,hc).norm(dim=1,keepdim=True)
            e=F.normalize(torch.einsum('ndk,nk->nd',Qrl,torch.einsum('ndk,nd->nk',Qrl,hc)),dim=1)
            return ((hc*e).sum(1,keepdim=True)-nj-(h*e).sum(1,keepdim=True))*e
        return fn
    return {l:mk(l) for l in Q}
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
rows={}; flat=[]
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); posn=content_positions(ids,CAPP(it["cap"])); pos_index={p:i for i,p in enumerate(posn)}
    pt=torch.tensor(posn,device=dev); n=len(posn); Ci=sid(it["curr"]); base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in Ci))
    cache=cache_all(ids,BAND); excl=logits_all(ids)[pt].topk(EXCL_TOP,dim=1).indices
    alias_ids=sorted({i for s in (it["ctry"],it["cap"],it["lang"],it["ctry"].lower()) for i in sid(s)})
    Qs={k:{} for k in KS}; Qr={(k,sd):{} for k in KS for sd in SEEDS}; Qu={(k,sd):{} for k in KS for sd in SEEDS}; Q1={}; Qv={}; Qa={}
    clean_lp=torch.log_softmax(logits_last(ids),-1)
    with torch.no_grad():
        for l in BAND:
            Q1[l]=torch.linalg.qr(lensvec(l,sid(it["ctry"]))[:,None])[0][None].expand(n,-1,-1)
            Qv[l]=torch.linalg.qr(atoms(l,sid(it["ctry"])).T)[0][None].expand(n,-1,-1)
            Qa[l]=torch.linalg.qr(atoms(l,alias_ids).T)[0][None].expand(n,-1,-1)
            lr=lens_readout(cache[l][pt],l); lr.scatter_(1,excl,-1e9); top=lr.topk(max(KS),dim=1).indices
            for k in KS:
                sel=top[:,:k]; A=atoms(l,sel.flatten().tolist()).view(n,k,DM).transpose(1,2)
                Qs[k][l]=torch.linalg.qr(A)[0]
                for sd in SEEDS:
                    Qr[(k,sd)][l]=torch.linalg.qr(torch.randn(n,DM,k,generator=gens[sd],device=dev))[0]
                    ur=torch.randint(VOC,(n*k,),generator=gens[sd],device=dev).tolist()
                    Qu[(k,sd)][l]=torch.linalg.qr(atoms(l,ur).view(n,k,DM).transpose(1,2))[0]
    arms={"1 vector":proj_fns(Q1,pos_index),"1 vector variants":proj_fns(Qv,pos_index),"1+aliases":proj_fns(Qa,pos_index)}
    for k in KS:
        arms[f"top{k} J-space"]=proj_fns(Qs[k],pos_index)
        for sd in SEEDS:
            arms[f"rand{k} matched|{sd}"]=rand_fns(Qs[k],Qr[(k,sd)],pos_index); arms[f"unrel{k} J-space|{sd}"]=proj_fns(Qu[(k,sd)],pos_index)
            arms[f"unrel{k} J-space matched|{sd}"]=rand_fns(Qs[k],Qu[(k,sd)],pos_index)
    for name,fns in arms.items():
        with Intervene(fns,posn,ids) as hk:
            lp=torch.log_softmax(logits_last(ids),-1); kl=float((clean_lp.exp()*(clean_lp-lp)).sum())
            sc=score(ids,it["curr"],Ci,"prefix",base_lp)
        base,_,sd=name.partition("|")
        sc.update(item=it["ctry"],arm=base,seed=int(sd) if sd else None,keep=sc["hit"],r_true=sc["rank_t"],ratio=hk.ratio(),kl=kl)
        rows.setdefault(base,[]).append(sc); flat.append(sc)
print(f"E6 | n={len(ITEMS)} | true answer still produced after ablation (paper: heavy top-10 ablation -> near 0 on multi-hop)\n")
out={}
print("  random and unrelated arms pool three seeds (n = items x 3); per-seed counts in brackets; KL = next-token KL from clean (severity)")
for name in ["1 vector","1 vector variants","1+aliases"]+[x for k in KS for x in (f"top{k} J-space",f"unrel{k} J-space",f"unrel{k} J-space matched",f"rand{k} matched")]:
    r=rows[name]; k=sum(x["keep"] for x in r); n=len(r)
    per_seed={sd:sum(x["keep"] for x in r if x["seed"]==sd) for sd in SEEDS} if r[0]["seed"] is not None else None
    print(f"  {name:26s}  kept {k:3d}/{n:3d} {str(list(per_seed.values())) if per_seed else '':12s}  med rank(true) {med([x['r_true'] for x in r]):6.0f}"
          f"   med KL {med([x['kl'] for x in r]):.3f}   realized/intended {med([x['ratio'] for x in r]):.3f}   overflowed {n_bad(r)}")
    out[name]=dict(kept=k,n=n,rank_true=med([x['r_true'] for x in r]),kl=med([x['kl'] for x in r]),overflow=n_bad(r),
                   kept_per_seed=per_seed)
rows_csv("e6",flat); log("e6",out)

# One-step selectivity control. If top-10 J-space ablation breaks a trivial one-step answer as often as the two-hop
# currency answer, the ablation is breaking output generally, not multi-step use of the workspace. Same selection,
# exclusion and sites; arms: top-10 J-space and its two norm-matched controls (seed 1). Prompts answered correctly
# unedited only.
ONESTEP=[("the opposite of hot","cold"),("the opposite of up","down"),("the opposite of big","small"),("the opposite of day","night"),
         ("the opposite of black","white"),("the colour of grass","green"),("the colour of a clear sky","blue"),("the animal that barks","dog"),
         ("the animal that meows","cat"),("the first month of the year","January"),("the day after Monday","Tuesday"),("frozen water","ice"),
         ("the opposite of yes","no"),("the plural of mouse","mice"),("the past tense of go","went"),("the colour of a ripe banana","yellow"),
         ("the opposite of left","right"),("the opposite of fast","slow"),("the opposite of wet","dry"),("a baby cat","kitten")]
k1s=max(KS); rows1=[]
for i_,(q_,ans_) in enumerate(ONESTEP):
    p=(f"Q: In one word, what is {q_}?\nA:" if PROMPT_MODE=="chat" else f"{q_[0].upper()+q_[1:]} is"); ids=encode(p); A_=sid(ans_)   # the currency prompts' format
    g0,lg0=greedy_with_logits(ids)
    if not hit_str(g0,ans_): continue
    posn=content_positions(ids,p); pos_index={p_:i for i,p_ in enumerate(posn)}; pt=torch.tensor(posn,device=dev); n=len(posn)
    base_lp=float(max(torch.log_softmax(lg0,-1)[i] for i in A_)); cache=cache_all(ids,BAND); excl=logits_all(ids)[pt].topk(EXCL_TOP,dim=1).indices
    Qs1={}; Qr1={}; Qu1={}; gq=torch.Generator(device=dev).manual_seed(100+i_)
    with torch.no_grad():
        for l in BAND:
            lr=lens_readout(cache[l][pt],l); lr.scatter_(1,excl,-1e9); top=lr.topk(k1s,dim=1).indices
            Qs1[l]=torch.linalg.qr(atoms(l,top.flatten().tolist()).view(n,k1s,DM).transpose(1,2))[0]
            Qr1[l]=torch.linalg.qr(torch.randn(n,DM,k1s,generator=gq,device=dev))[0]
            Qu1[l]=torch.linalg.qr(atoms(l,torch.randint(VOC,(n*k1s,),generator=gq,device=dev).tolist()).view(n,k1s,DM).transpose(1,2))[0]
    for name,fns in ((f"top{k1s} J-space",proj_fns(Qs1,pos_index)),(f"rand{k1s} matched",rand_fns(Qs1,Qr1,pos_index)),(f"unrel{k1s} J-space matched",rand_fns(Qs1,Qu1,pos_index))):
        with Intervene(fns,posn,ids) as hk: sc=score(ids,ans_,A_,"prefix",base_lp)
        sc.update(item=q_,arm=name,keep=sc["hit"],ratio=hk.ratio()); rows1.append(sc)
rows_csv("e6_onestep",rows1); out1={"n_prompts_correct":len({r["item"] for r in rows1}),"n_prompts":len(ONESTEP)}
print(f"\nE6 one-step selectivity control: {out1['n_prompts_correct']}/{len(ONESTEP)} trivial prompts answered correctly unedited")
for name in (f"top{k1s} J-space",f"rand{k1s} matched",f"unrel{k1s} J-space matched"):
    r=[x for x in rows1 if x["arm"]==name]; k=sum(x["keep"] for x in r); n=len(r); two=out.get(name,{})
    print(f"  {name:26s} one-step kept {k:2d}/{n:<2d}   two-hop currency kept {two.get('kept','-')}/{two.get('n','-')}   overflowed {n_bad(r)}")
    out1[name]=dict(kept=k,n=n,overflow=n_bad(r))
log("e6_onestep",out1)

print("pre-registered reading rules for E6: ANALYSIS_PLAN.json")

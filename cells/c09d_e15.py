# 13. E9  The learned write: can any direction at the swap's budget install the intermediate upstream?
# Question : E3 shows that pushing along the lens direction at the swap norm does not change the second-hop answer. Is
#            that a fact about the lens direction, or about the budget? Optimize a per-layer vector at the question tokens
#            (never the answer position), constrained to at most KAPPA times the swap norm at each layer, to make the model
#            produce the target's currency. Then read the learned vectors with the lens: do they look like the intermediate
#            (the country), like the answer (the currency), or like nothing?
# Design   : N_LEARN currency items. Per item, one trainable vector d_l per band layer at the question tokens, applied as a
#            clamp like every write in E3: at each band layer the coordinate along unit(d_l) is held at its clean value
#            plus |d_l| (clean residual cached per prompt), so the displacement along the learned direction does not
#            accumulate across layers and |d_l| <= KAPPA * N_l is the same budget as a KAPPA-scaled push in E3. Adam for
#            STEPS steps on the log-probability of the target's first token at the answer position, projected after every
#            step onto the norm ball KAPPA * N_l. Arms scored with the greedy answer: learned at question tokens; learned
#            at the answer position only (the "say the word" control); random vectors at the same budget. Transfer: the
#            learned question-token vectors applied to a rephrased prompt for the same item.
# Readout  : cosine of each learned vector to the target country's and the target currency's lens directions, and the
#            lens top-3 tokens of the learned vector, at three band layers.
# Output   : results.json["e9"]; rows_e9.csv.
import numpy as np, torch, torch.nn.functional as F
N_LEARN,STEPS,KAPPA,LR=24,40,2.0,0.05
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
ALT_TPL=("Q: Name, in one word, the official currency of the nation whose capital city is {cap}.\nA:" if PROMPT_MODE=="chat"
        else "The official currency used in the nation whose capital city is {cap} is the")   # a rephrasing in the currency prompts' format
# transfer is scored only on items whose rephrased prompt is answered correctly with no intervention (count printed)
for p in hf.parameters(): p.requires_grad_(False)
class AddParams:
    """forward hooks that clamp along a trainable vector per layer at given positions; the vectors carry the graph.
    At layer l the coordinate of the residual along unit(d_l) is set to its clean value plus |d_l| (a push_clamp whose
    direction and amount are learned), so repeating it across the band does not compound."""
    def __init__(self,deltas,posn,clean): self.deltas=deltas; self.posn=torch.tensor(posn,device=dev); self.clean=clean; self.hs=[]
    def __enter__(self):
        for l,dl in self.deltas.items():
            def hook(m,i,o,dl=dl,l=l):
                t=o[0] if isinstance(o,tuple) else o; q=self.posn[self.posn<min(t.shape[1],self.clean[l].shape[0])]
                h=t[0,q].float(); hc=self.clean[l][q].float(); n=dl.norm().clamp_min(1e-8); u=dl/n
                d=((hc@u+n)-h@u)[:,None]*u[None,:]
                t2=t.clone(); t2[0,q]=(h+d).to(t.dtype)
                return (t2,)+tuple(o[1:]) if isinstance(o,tuple) else t2
            self.hs.append(dec[l].register_forward_hook(hook))
        return self
    def __exit__(self,*a):
        for h in self.hs: h.remove()
def learn(ids,posn,T_ids,Nl,clean):
    gi=torch.Generator(device=dev).manual_seed(1)                     # small random start: the clamp needs a direction
    deltas={l:(1e-3*Nl[l]*F.normalize(torch.randn(DM,generator=gi,device=dev),dim=0)).requires_grad_(True) for l in BAND}
    opt=torch.optim.Adam(deltas.values(),lr=LR)
    for step in range(STEPS):
        with torch.enable_grad(), AddParams(deltas,posn,clean):
            lp=torch.log_softmax(hf(input_ids=ids,use_cache=False).logits[0,-1].float(),-1)
            loss=-torch.logsumexp(torch.stack([lp[i] for i in T_ids]),0)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for l,dl in deltas.items():
                n=dl.norm(); cap=KAPPA*Nl[l]
                if n>cap: dl.mul_(cap/n)
    return {l:dl.detach() for l,dl in deltas.items()},float(loss)
rows=[]; cos_country=[]; cos_currency=[]; readouts=[]
for it in ITEMS[:N_LEARN]:
    ids=encode(CAPP(it["cap"])); T=ids.shape[1]; posn=[p for p in content_positions(ids,CAPP(it["cap"])) if p!=T-1]
    T_ids,A_ids=sid(it["acurr"]),sid(it["curr"]); base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in T_ids))
    c=cache_all(ids,BAND); vs={l:lensvec(l,sid(it["ctry"])) for l in BAND}; vt={l:lensvec(l,sid(it["actry"])) for l in BAND}
    Nl={l:float(swap_delta(c[l][posn].float(),vs[l],vt[l]).norm(dim=-1).median()) for l in BAND}
    d_q,loss_q=learn(ids,posn,T_ids,Nl,c); d_a,loss_a=learn(ids,[T-1],T_ids,Nl,c)
    g=torch.Generator(device=dev).manual_seed(0); d_r={l:KAPPA*Nl[l]*F.normalize(torch.randn(DM,generator=g,device=dev),dim=0) for l in BAND}
    arms={"learned @ question tokens":(d_q,posn),"learned @ answer position":(d_a,[T-1]),"random @ budget, question tokens":(d_r,posn)}
    for name,(d,pp) in arms.items():
        with torch.no_grad(), AddParams(d,pp,c): sc=score(ids,it["acurr"],T_ids,"prefix",base_lp,it["curr"],A_ids,it["actry"])
        sc.update(item=it["ctry"],arm=name,budget_used=float(np.median([d[l].norm().item()/max(Nl[l],1e-9) for l in BAND]))); rows.append(sc)
    ids2=encode(ALT_TPL.format(cap=it["cap"])); T2=ids2.shape[1]; posn2=[p for p in content_positions(ids2,ALT_TPL.format(cap=it["cap"])) if p!=T2-1]
    base2=float(max(torch.log_softmax(logits_last(ids2),-1)[i] for i in T_ids)); alt_clean=hit_str(greedy(ids2),it["curr"])
    if alt_clean:                                                      # transfer only where the rephrased prompt works unedited
        c2=cache_all(ids2,BAND)
        with torch.no_grad(), AddParams(d_q,posn2,c2): sc=score(ids2,it["acurr"],T_ids,"prefix",base2,it["curr"],A_ids,it["actry"])
        sc.update(item=it["ctry"],arm="learned @ question tokens, transferred to a rephrased prompt",budget_used=float("nan")); rows.append(sc)
    for l in BAND:
        u=F.normalize(d_q[l],dim=0); cos_country.append(float(u@F.normalize(vt[l],dim=0))); cos_currency.append(float(u@F.normalize(lensvec(l,T_ids),dim=0)))
    L3=[BAND[0],BAND[len(BAND)//2],BAND[-1]]
    readouts.append({str(l):[tok.decode([x]).strip() for x in lens_readout(d_q[l][None,:],l)[0].topk(3).indices.tolist()] for l in L3})
rows_csv("e9",rows)
n=len(ITEMS[:N_LEARN])
print(f"E9 | n={n} items | {STEPS} Adam steps | budget {KAPPA}x the per-layer swap norm | band {BAND[0]}-{BAND[-1]}\n")
print(f"  {'arm':56s} {'produced':>9s} {'top-1':>7s} {'d logp':>7s}   {'said':>6s} {'kept':>6s}  budget used")
out={"n":n,"steps":STEPS,"kappa":KAPPA}
for name in ("learned @ question tokens","learned @ answer position","random @ budget, question tokens","learned @ question tokens, transferred to a rephrased prompt"):
    r=[x for x in rows if x["arm"]==name]; nr=len(r); k=sum(x["hit"] for x in r); k1=sum(x["top1"] for x in r); sd=sum(x["said"] for x in r); kt=sum(x["kept"] for x in r)
    print(f"  {name:56s} {k:3d}/{nr:<3d}   {k1:3d}/{nr:<3d} {med([x['dlp_t'] for x in r]):+7.2f}   {sd:3d}/{nr:<3d} {kt:3d}/{nr:<3d}  {med([x['budget_used'] for x in r]):.2f}  overflowed {n_bad(r)}")
    out[name]=dict(hit=k,top1=k1,dlp=med([x['dlp_t'] for x in r]),said=sd,kept=kt,n=nr)
print(f"  transfer is scored on the {out['learned @ question tokens, transferred to a rephrased prompt']['n']}/{n} items whose rephrased prompt is answered correctly unedited")
print(f"\n  learned question-token vectors: cos to the target country's lens direction median {np.median(cos_country):+.3f}, to the target currency's {np.median(cos_currency):+.3f}")
print("  lens top-3 of the learned vector (first 4 items, three band layers):")
for it,rd in zip(ITEMS[:4],readouts): print(f"    {it['ctry']:12s} -> {it['actry']:12s}  {rd}")
out.update(cos_to_country=float(np.median(cos_country)),cos_to_currency=float(np.median(cos_currency)),readouts=readouts[:8])
log("e9",out)

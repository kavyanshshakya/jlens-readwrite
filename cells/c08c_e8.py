# 15. E11  Depth onset: the intermediate swap, the answer swap, and the write
# Question : the paper's smuggling control: if the intermediate's vector merely carried the answer, swapping the
#            intermediate and swapping the answer would act at the same depth; the paper finds the intermediate swap
#            acts a median 17% earlier. Does it here?
# Design   : the paper's swap (paper vector convention, alpha 1, every position) restricted to a sliding window of
#            source layers (width W_LAYERS, step W_STEP) over the whole depth. Two arms per window: swap the
#            intermediate (source country -> target country) and swap the answer (source currency -> target
#            currency). Continuous metric, as in the paper's Figure 15 right: change in log-probability of the
#            target currency's first token at the answer position; also of the target country's first token.
#            A third arm adds the target's lens vector in the same windows and tracks the shift toward the target's
#            name, which localizes where a write is turned into a word.
# Metric   : per-window median log-prob shift; onset = first window where the median reaches half its maximum;
#            onset difference in percent depth (paper: intermediate ~17 points earlier).
# Output   : results.json["e11"]; rows_e11.csv; figure fig_e11.png.
import numpy as np, torch
W_LAYERS,W_STEP=CONFIG["depth_window"],CONFIG["depth_step"]
windows=[LAYERS[i:i+W_LAYERS] for i in range(0,len(LAYERS)-W_LAYERS+1,W_STEP)]
def lp_first(ids,tok_ids):
    lg=torch.log_softmax(logits_last(ids),-1); return float(max(lg[i] for i in tok_ids))
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
prof={"intermediate":[],"answer":[],"intermediate->country":[],"add-target->country":[]}
for it in ITEMS:
    ids=encode(CAPP(it["cap"])); posn=list(range(ids.shape[1])); Cai,Ai=sid(it["acurr"]),sid(it["actry"])
    base_c,base_a=lp_first(ids,Cai),lp_first(ids,Ai)
    vi={l:lensvec_paper(l,sid(it["ctry"])) for l in LAYERS}; wi={l:lensvec_paper(l,sid(it["actry"])) for l in LAYERS}
    va={l:lensvec_paper(l,sid(it["curr"])) for l in LAYERS}; wa={l:lensvec_paper(l,sid(it["acurr"])) for l in LAYERS}
    ri=[]; ra=[]; rc=[]; rd=[]
    for win in windows:
        with Intervene({l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vi[l],wi[l],1.0)) for l in win},posn,ids): ri.append(lp_first(ids,Cai)-base_c); rc.append(lp_first(ids,Ai)-base_a)
        with Intervene({l:(lambda h,hc,q,l=l: swap_clamp(h,hc,va[l],wa[l],1.0)) for l in win},posn,ids): ra.append(lp_first(ids,Cai)-base_c)
        with Intervene({l:(lambda h,hc,q,l=l: push_clamp(h,hc,wi[l],swap_delta(hc,vi[l],wi[l]).norm(dim=-1,keepdim=True))) for l in win},posn,ids): rd.append(lp_first(ids,Ai)-base_a)
    prof["intermediate"].append(ri); prof["answer"].append(ra); prof["intermediate->country"].append(rc); prof["add-target->country"].append(rd)
depth=[100*np.mean(w)/NL for w in windows]
medians={k:np.nanmedian(np.array(v),axis=0) for k,v in prof.items()}
def onset(m):
    m=np.array(m); mx=m.max()
    if mx<=0: return float("nan")
    return depth[int(np.argmax(m>=0.5*mx))]
print(f"E11 | n={len(ITEMS)} | {len(windows)} windows of {W_LAYERS} layers | paper vectors, alpha 1, every position\n")
print("depth%   int->currency   ans->currency   int->country   add-target->country")
for d_,a,b,c,e in zip(depth,medians["intermediate"],medians["answer"],medians["intermediate->country"],medians["add-target->country"]): print(f"  {d_:5.0f}     {a:+8.2f}        {b:+8.2f}        {c:+8.2f}        {e:+8.2f}")
oi,oa=onset(medians["intermediate"]),onset(medians["answer"])
print(f"\nonset (half-max) depth: intermediate swap {oi:.0f}%, answer swap {oa:.0f}%, difference {oa-oi:+.0f} points (paper: intermediate ~17 points earlier)")
print(f"peak median shift toward the target currency: intermediate {np.nanmax(medians['intermediate']):+.2f} nats, answer {np.nanmax(medians['answer']):+.2f} nats")
rows_csv("e11",[dict(depth=d,intermediate=a,answer=b,country=c,add_target_country=e) for d,a,b,c,e in zip(depth,medians["intermediate"],medians["answer"],medians["intermediate->country"],medians["add-target->country"])])
log("e11",dict(depth=depth,intermediate=medians["intermediate"].tolist(),answer=medians["answer"].tolist(),intermediate_country=medians["intermediate->country"].tolist(),add_target_country=medians["add-target->country"].tolist(),onset_int=oi,onset_ans=oa,onset_add=onset(medians["add-target->country"])))

print("pre-registered reading rules for E11: ANALYSIS_PLAN.json")

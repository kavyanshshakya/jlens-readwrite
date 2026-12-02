# 18. Raw examples, with the lens readouts on the clean prompt
# Two items per task, chosen by random.seed(0), not by hand: the prompt, the clean answer and its top-5 next tokens, then
# the answer under the paper's swap at alpha 1 at every position, the swap at alpha 2, remove-at-norm at alpha 2 and
# add-only at alpha 2 (question tokens plus the answer position). Raw outputs catch scoring problems that rates hide.
import random, torch
def top5(lg): return [f"{tok.decode([t])!r}:{lg[t]:.1f}" for t in lg.topk(5).indices.tolist()]
random.seed(0)
for task,items in ITEMS_BY_TASK.items():
    PROMPT_MODE,capp=CAPP_BY_TASK[task]
    for it in random.sample(items,min(2,len(items))):
        ids=encode(capp(it["cue"])); posn=item_sites(it,ids,capp(it["cue"])); s,t=it["inter"],it["alt_inter"]
        vs={l:lensvec(l,sid(s)) for l in BAND}; vt={l:lensvec(l,sid(t)) for l in BAND}
        print(f"\n[{task}: {s} -> {t}]  prompt: {tok.decode(ids[0])!r}")
        cache=cache_all(ids,BAND); L3=[BAND[0],BAND[len(BAND)//2],BAND[-1]]
        print("  lens top-3 at the answer position, layers "+", ".join(map(str,L3))+":",[[tok.decode([x]).strip() for x in lens_readout(cache[l][-1:],l)[0].topk(3).indices.tolist()] for l in L3])
        print("  clean       :",repr(greedy(ids)),top5(logits_last(ids)))
        with Intervene({l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},list(range(ids.shape[1])),ids): print("  swap x1 all :",repr(greedy(ids)),top5(logits_last(ids)))
        with Intervene({l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],2.0)) for l in BAND},posn,ids): print("  swap x2     :",repr(greedy(ids)),top5(logits_last(ids)))
        with Intervene({l:(lambda h,hc,q,l=l: push_clamp(h,hc,vs[l],-2.0*swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND},posn,ids): print("  remove x2   :",repr(greedy(ids)),top5(logits_last(ids)))
        with Intervene({l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],2.0*swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND},posn,ids): print("  add-only x2 :",repr(greedy(ids)),top5(logits_last(ids)))
print("\nItems chosen by random.seed(0), not by hand.")

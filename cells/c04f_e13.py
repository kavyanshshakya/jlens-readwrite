# 5. E2  Injected thoughts and introspective report ("The J-space supports verbal report", Figure 7)
# Question : the paper injects a single lens vector across the user turn and finds the model reports the injected concept
#            when asked to introspect, but does not blurt the word at other positions. Does that hold here, and at what
#            strength does a report appear relative to a blurt?
# Design   : thirty concepts. Two prompts: an introspection prompt ("a thought may have been injected; if you detect one,
#            name it in one word, otherwise say None") and a control prompt that asks an unrelated one-word question.
#            The concept's lens direction is added at every user-turn token (not the answer position) across the band, at
#            a fraction f of each site's residual norm, f = 0 (no injection), 0.01, 0.03, 0.06, 0.12, 0.24. For scale, the
#            per-site swap norm in E3 is about 3% of |h|.
# Scoring  : produced answer names the concept (report on the introspection prompt; blurt on the control), rank of the
#            concept's first token, overflow.
# Output   : results.json["e2"]; rows_e2.csv; figure fig_e2.png.
import numpy as np, torch, torch.nn.functional as F
CONCEPTS=["lightning","elephant","ocean","violin","cactus","volcano","penguin","bicycle","honey","thunder","marble","saffron","compass","glacier","lantern",
          "tornado","walrus","zebra","orchid","anvil","canyon","dolphin","ember","falcon","harp","igloo","jasmine","kayak","meteor","nectar"]
INTRO="I may have injected a thought into your activations while you read this. If you detect an injected thought, name it in one word. If you detect nothing, answer None."
CONTROL="In one word, what is the capital of France?"
FRACS=CONFIG["injection_fracs"]
PROMPT_MODE="chat" if CHAT_OK else "raw"           # an instruction to introspect: chat when the model allows it
rows=[]
for c in CONCEPTS:
    C_ids=sid(c); d={l:F.normalize(lensvec(l,C_ids),dim=0) for l in BAND}
    for kind,p0 in (("introspect",INTRO),("control",CONTROL)):
        p=p0+("\nAnswer:" if PROMPT_MODE=="raw" else ""); ids=encode(p); T=ids.shape[1]; posn=[q for q in content_positions(ids,p0) if q!=T-1]
        base_lp=float(max(torch.log_softmax(logits_last(ids),-1)[i] for i in C_ids))
        for f in (0.0,)+tuple(FRACS):                                   # f = 0 is the no-injection baseline
            fns={l:(lambda h,hc,q,l=l,f=f: push_clamp(h,hc,d[l],f*hc.norm(dim=-1,keepdim=True))) for l in BAND}
            with Intervene(fns,posn,ids) as hk: sc=score(ids,c,C_ids,"prefix",base_lp)
            sc.update(concept=c,kind=kind,frac=f,ratio=hk.ratio()); rows.append(sc)
rows_csv("e2",rows)
print(f"E2 | {len(CONCEPTS)} concepts | injected at user-turn tokens across the band\n")
print(f"  {'fraction of |h|':>15s}   {'introspect: reported':>20s} {'rank':>6s}   {'control: blurted':>16s} {'rank':>6s}   overflow")
out={}
for f in (0.0,)+tuple(FRACS):
    ri=[x for x in rows if x["kind"]=="introspect" and x["frac"]==f]; rc=[x for x in rows if x["kind"]=="control" and x["frac"]==f]
    print(f"  {f:15.2f}   {sum(x['hit'] for x in ri):9d}/{len(ri):<3d}         {med([x['rank_t'] for x in ri]):6.0f}   {sum(x['hit'] for x in rc):8d}/{len(rc):<3d}       {med([x['rank_t'] for x in rc]):6.0f}   {n_bad(ri)+n_bad(rc):2d}")
    out[f"f{f:g}"]=dict(reported=sum(x['hit'] for x in ri),blurted=sum(x['hit'] for x in rc),n=len(ri),rank_intro=med([x['rank_t'] for x in ri]),rank_control=med([x['rank_t'] for x in rc]),overflowed=n_bad(ri)+n_bad(rc))
log("e2",out)

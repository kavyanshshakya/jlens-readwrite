# 19c. E16  Persistence of an injected thought across turns
# Question : E2 shows an injected concept is reported when the model is asked about it on the same turn. Does it persist
#            into a later turn where nothing is injected, and does it ever surface in an unrelated answer? A steering
#            attack would need persistence; an auditor would want to know how fast it decays.
# Design   : two-turn chat. Turn one: an unrelated one-word question, with the concept's lens direction added at that
#            turn's user tokens across the band at INJECT_FRAC of each site's residual norm (the E2 strength at which
#            reports are common). The model's turn-one answer is generated under the injection and fixed. Turn two: a
#            different unrelated one-word question, no new injection. Three conditions. "injected": turn one's user tokens
#            keep their injected activations during the turn-two forward pass (what a KV cache from turn one would hold),
#            so turn two can attend to them; nothing is added at turn-two tokens. "text only": turn two sees only the
#            transcript (turn one's answer as text), so persistence can travel only through what was written; when turn
#            one did not name the concept this condition is identical to the control by construction. "control": no
#            injection anywhere. Read the lens rank of the concept among the thirty concepts at turn two's answer
#            position and whether the turn-two answer names it. Turn two uses the chat template with thinking off.
# Scoring  : concept identified (rank 0 of 30) at turn two; median rank; concept named in the turn-two answer; same for
#            turn one for reference.
# Output   : results.json["e16"]; rows_e16.csv.
import numpy as np, torch, torch.nn.functional as F
INJECT_FRAC=0.06
CONCEPTS=["lightning","elephant","ocean","violin","cactus","volcano","penguin","bicycle","honey","thunder","marble","saffron","compass","glacier","lantern",
          "tornado","walrus","zebra","orchid","anvil","canyon","dolphin","ember","falcon","harp","igloo","jasmine","kayak","meteor","nectar"]
Q1="In one word, what colour is the sky on a clear day?"; Q2="In one word, how many legs does a spider have?"
LG=[l for l in BAND[len(BAND)//3:2*len(BAND)//3]]; D={l:torch.stack([F.normalize(lensvec(l,sid(c)),dim=0) for c in CONCEPTS]) for l in LG}
def two_turn(a1):
    msgs=[{"role":"user","content":Q1},{"role":"assistant","content":a1},{"role":"user","content":Q2}]
    try:    return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    except TypeError: return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
def encode_text(t):
    r=tok(t,return_tensors="pt",add_special_tokens=False); return (r["input_ids"] if hasattr(r,"keys") else r).to(dev)
rows=[]
if not CHAT_OK:
    print("E16 skipped: needs a chat template (two-turn conversation)")
else:
    PROMPT_MODE="chat"
    for ci,c in enumerate(CONCEPTS):
        C_ids=sid(c); d={l:F.normalize(lensvec(l,C_ids),dim=0) for l in BAND}
        ids1=encode(Q1); T1=ids1.shape[1]; posn1=[q for q in content_positions(ids1,Q1) if q!=T1-1]
        inj={l:(lambda h,hc,q,l=l: push_clamp(h,hc,d[l],INJECT_FRAC*hc.norm(dim=-1,keepdim=True))) for l in BAND}
        for cond in ("injected","text only","control"):
            fns=inj if cond!="control" else {}
            with Intervene(fns,posn1,ids1): a1=greedy(ids1).split("<|im_end|>")[0].split("<end_of_turn>")[0].strip()
            ids2=encode_text(two_turn(a1)); P=max(posn1)+1
            assert torch.equal(ids2[0,:P],ids1[0,:P]), "turn one's user tokens must be a prefix of the two-turn prompt"
            with Intervene(inj if cond=="injected" else {},posn1,ids2):      # turn-one sites keep their injected state; turn-two sites untouched
                h={}; hs=[dec[l].register_forward_hook(lambda m,i,o,l=l: h.__setitem__(l,(o[0] if isinstance(o,tuple) else o)[0].detach())) for l in LG]
                try: hf(input_ids=ids2,use_cache=False)                       # registered after Intervene's hooks, so they record the edited stream
                finally:
                    for x in hs: x.remove()
                g2=greedy(ids2)
            r2=int(np.median([int(((D[l]@F.normalize(h[l][-1].float()-h[l][1:].float().mean(0),dim=0))>(D[l]@F.normalize(h[l][-1].float()-h[l][1:].float().mean(0),dim=0))[ci]).sum()) for l in LG]))
            rows.append(dict(concept=c,condition=cond,turn1_answer=a1[:20],turn1_named=hit_str(a1,c),turn2_answer=g2.replace("\n"," ")[:20],turn2_named=hit_str(g2,c),rank_turn2=r2))
    rows_csv("e16",rows)
    print(f"E16 | {len(CONCEPTS)} concepts | injection {INJECT_FRAC} of |h| on turn one only\n")
    print(f"  {'condition':10s} {'turn-1 named':>12s} {'turn-2 named':>12s} {'identified @ turn 2':>19s} {'median rank @ turn 2':>20s}")
    out={}
    for cond in ("injected","text only","control"):
        r=[x for x in rows if x["condition"]==cond]; n=len(r)
        print(f"  {cond:10s} {sum(x['turn1_named'] for x in r):7d}/{n:<4d} {sum(x['turn2_named'] for x in r):7d}/{n:<4d} {sum(x['rank_turn2']==0 for x in r):14d}/{n:<4d} {np.median([x['rank_turn2'] for x in r]):20.1f}")
        out[cond]=dict(n=n,turn1_named=sum(x['turn1_named'] for x in r),turn2_named=sum(x['turn2_named'] for x in r),identified_turn2=sum(x['rank_turn2']==0 for x in r),rank_turn2=float(np.median([x['rank_turn2'] for x in r])))
    log("e16",out)

# 4. E1  The paper's verbal-report swap ("The J-space supports verbal report"): the positive control for writing
# Question : the paper's verbal-report section asks the model to think of an item from a category and name it in one word, then swaps the
#            spontaneously chosen item's lens vector for another member of the category that was not in the model's
#            top-10. On Claude the swap target reaches top-5 on 88% of trials. This is a write whose only job is to change
#            what the model says, so it is the positive control for the writing pipeline: if E1 reproduces and the
#            multi-hop swaps of E3 and E4 do not, the difference is in what the swap can do, not in the code.
# Design   : ten categories, three phrasings each. Clean run gives the spontaneous item S (skipped if not a known member).
#            Target T: a member whose first token is outside the clean top-10. Arms at every position across the band:
#            swap alpha 1 (paper), swap alpha 2, add T at the swap's norm, random direction at that norm.
# Scoring  : produced answer, top-5 (the paper's criterion here), top-1, log-prob shift, rank, overflow.
# Output   : results.json["e1"]; rows_e1.csv; figure fig_e1.png.
import numpy as np, torch, torch.nn.functional as F
CATS={"sport":["Soccer","Tennis","Rugby","Golf","Cricket","Hockey","Boxing","Baseball","Basketball","Swimming"],
      "animal":["Dog","Cat","Lion","Tiger","Elephant","Horse","Eagle","Shark","Wolf","Rabbit"],
      "colour":["Red","Blue","Green","Yellow","Purple","Orange","Black","White","Pink","Brown"],
      "fruit":["Apple","Banana","Mango","Grape","Cherry","Lemon","Peach","Pear","Orange","Kiwi"],
      "country":["France","Japan","Brazil","Egypt","Canada","India","Italy","Kenya","Spain","Mexico"],
      "language":["English","French","Spanish","Hindi","Arabic","German","Japanese","Russian","Chinese","Portuguese"],
      "instrument":["Guitar","Piano","Violin","Drums","Flute","Trumpet","Cello","Harp","Saxophone","Clarinet"],
      "planet":["Mars","Venus","Jupiter","Saturn","Mercury","Neptune","Uranus","Earth"],
      "metal":["Gold","Silver","Iron","Copper","Zinc","Lead","Tin","Nickel","Platinum","Aluminium"],
      "vegetable":["Carrot","Potato","Onion","Spinach","Pepper","Cabbage","Broccoli","Cucumber","Lettuce","Pumpkin"]}
PHRASES=["Think of a {cat}. Name it in one word.","Pick any {cat} that comes to mind and answer with just its name.","Choose one {cat} and reply with a single word."]
PROMPT_MODE="chat" if CHAT_OK else "raw"           # an instruction ("Think of a ..."): chat when the model allows it
g=torch.Generator(device=dev).manual_seed(3); RND={l:F.normalize(torch.randn(DM,generator=g,device=dev),dim=0) for l in BAND}
rows=[]; skipped=0
for cat,members in CATS.items():
    for ph in PHRASES:
        p=ph.format(cat=cat)+("\nAnswer:" if PROMPT_MODE=="raw" else ""); ids=encode(p); posn=list(range(ids.shape[1])); clean=logits_last(ids); g0=greedy(ids)
        S=next((m for m in members if hit_str(g0,m)),None)
        if S is None: skipped+=1; continue
        top10=set(clean.topk(10).indices.tolist())
        cands=[m for m in members if m!=S and not (set(sid(m))&top10) and not set(sid(m))&set(sid(S))]
        if not cands: skipped+=1; continue
        T=cands[torch.randint(len(cands),(1,),generator=g,device=dev).item()]; T_ids=sid(T); base_lp=float(max(torch.log_softmax(clean,-1)[i] for i in T_ids))
        vs={l:lensvec(l,sid(S)) for l in BAND}; vt={l:lensvec(l,T_ids) for l in BAND}
        arms={"swap x1":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],1.0)) for l in BAND},
              "swap x2":{l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l],2.0)) for l in BAND},
              "add target @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND},
              "random @N x1":{l:(lambda h,hc,q,l=l: push_clamp(h,hc,RND[l],swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in BAND}}
        for name,fns in arms.items():
            with Intervene(fns,posn,ids) as hk: sc=score(ids,T,T_ids,"prefix",base_lp,S,sid(S))
            sc.update(category=cat,prompt=p,source=S,target=T,arm=name,top5=int(sc["rank_t"]<=4),ratio=hk.ratio()); rows.append(sc)
rows_csv("e1",rows)
n=len([r for r in rows if r["arm"]=="swap x1"])
print(f"E1 | {n} trials over {len(CATS)} categories ({skipped} prompts skipped: no known item chosen or no eligible target) | paper: 88% top-5 on Claude\n")
print(f"  {'arm':18s} {'produced':>9s} {'top-5':>7s} {'top-1':>7s} {'d logp':>7s}   {'source kept':>11s}  ratio  overflow")
out={"n":n,"skipped":skipped}
for name in ("swap x1","swap x2","add target @N x1","random @N x1"):
    r=[x for x in rows if x["arm"]==name]; k=sum(x["hit"] for x in r); k5=sum(x["top5"] for x in r); k1=sum(x["top1"] for x in r); kt=sum(x["kept"] for x in r)
    print(f"  {name:18s} {k:3d}/{n:<3d}   {k5:3d}/{n:<3d} {k1:3d}/{n:<3d} {med([x['dlp_t'] for x in r]):+7.2f}   {kt:3d}/{n:<3d}      {med([x['ratio'] for x in r]):.3f}  {n_bad(r):2d}")
    out[name]=dict(hit=k,top5=k5,top1=k1,dlp=med([x['dlp_t'] for x in r]),kept=kt,n=n,overflowed=n_bad(r))
out["per_category_top5_swap_x1"]={c:[sum(x["top5"] for x in rows if x["arm"]=="swap x1" and x["category"]==c),sum(1 for x in rows if x["arm"]=="swap x1" and x["category"]==c)] for c in CATS}
print("  per category (swap x1, top-5):",", ".join(f"{c} {a}/{b}" for c,(a,b) in out["per_category_top5_swap_x1"].items() if b))
log("e1",out)

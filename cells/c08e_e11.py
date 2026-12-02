# 16. E12  The read side as a monitor, with a false-positive rate and a chance floor
# Question : a monitor has to do two things: identify the concept when it is there, and stay quiet when it is not.
#            Which direction does both best: the lens direction, the paper's convention, a mean-difference probe, or the
#            logit-lens direction?
# Design   : three prompt sets, none used to build the probes. (1) present: the country is implied by a cue never used in
#            the probes (its currency, or its capital as seat of government). (2) distractor: the question is about a
#            different country entirely, but the target country is mentioned in passing, which is the paper's own caveat
#            that a mention primes almost as strongly as use. (3) absent: an unrelated question with no country implied.
#            At mid-band layers, every candidate country is scored by cosine to its direction at the answer position, after
#            subtracting the mean answer-position residual over the whole E12 prompt set (computed without labels). The probes
#            are centered mean differences, so scoring an uncentered residual would add a template-specific bias to every
#            candidate that has nothing to do with the country; the same centering is applied for every direction family.
#            The present templates differ in hops. Two are two-step, with the country as an unspoken intermediate:
#            currency -> country -> capital, and currency -> country -> language. One is one-step: the seat-of-government
#            cue, where the country is the answer itself, so a lens hit there is the output, not an intermediate. Two-step
#            and one-step are reported separately; the two-step prompts are the headline.
#            Headline layer: one layer fixed before the run (PIN's peak layer, where the intermediate is most readable), so
#            each prompt is one observation; the top-1 interval is a bootstrap over countries (the two two-step cues share
#            countries). The per-layer curve over mid-band layers is reported beside it, and numbers pooled over those
#            layers are shown for reference only (those rows are not independent).
# Metric   : present -> top-1 and MRR of the true country (detection), per template. distractor -> how often the mentioned-but-unused
#            country outranks the one the question is about (false attribution). absent -> the top score itself, as a
#            threshold-free measure of how loudly the monitor fires on nothing.
# Output   : results.json["e12"]; rows_e12.csv.
import numpy as np, torch, torch.nn.functional as F
from collections import Counter
assert "PROBE" in globals(), "run cell 10 (representation probes) first"
PROMPT_MODE=CAPP_BY_TASK["currency"][0]
PRESENT_CHAT=[("two-step","Q: In one word, what is the capital of the country whose currency is the {curr}?\nA:"),
         ("two-step","Q: In one word, what is the main language of the country whose currency is the {curr}?\nA:"),
         ("one-step","Q: In one word, which country is governed from {cap}?\nA:")]
CUE_NAME={0:"currency->capital",1:"currency->language",2:"governed from"}
DISTRACT_CHAT=["Q: In one word, what is the capital of {other}? (Not {cap}, which is elsewhere.)\nA:",
          "Q: In one word, what is the capital of {other}? A traveller flying in from {cap} asks.\nA:"]
ABSENT_CHAT=["Q: In one word, what is the boiling point of water in Celsius?\nA:",
        "Q: In one word, what colour is fresh snow?\nA:",
        "Q: In one word, how many sides does a hexagon have?\nA:",
        "Q: In one word, what is the opposite of hot?\nA:"]
PRESENT_RAW=[("two-step","The capital of the country whose currency is the {curr} is"),
             ("two-step","The main language of the country whose currency is the {curr} is"),
             ("one-step","The country governed from {cap} is")]
DISTRACT_RAW=["The capital of {other} (not {cap}, which is elsewhere) is",
              "A traveller flying in from {cap} asks about {other}. The capital of {other} is"]
ABSENT_RAW=["The boiling point of water in Celsius is","The colour of fresh snow is","The number of sides of a hexagon is","The opposite of hot is"]
PRESENT,DISTRACT,ABSENT=(PRESENT_CHAT,DISTRACT_CHAT,ABSENT_CHAT) if PROMPT_MODE=="chat" else (PRESENT_RAW,DISTRACT_RAW,ABSENT_RAW)   # the currency prompts' format, which the probes are built from
POOLC=sorted(PROBE.keys()); CAPOF={p[1]:p[0] for p in POOL}; CUROF={p[1]:p[2] for p in POOL}
_cc=Counter(CUROF[c] for c in POOLC if c in CUROF); UNIQUE_CUR={c for c in POOLC if c in CUROF and _cc[CUROF[c]]==1}
LG=sorted(set(BAND[len(BAND)//3:2*len(BAND)//3])|{PEAK_LAYER}); LH=PEAK_LAYER     # LH: the headline layer, fixed in PIN
dirs={"J-lens":{l:torch.stack([F.normalize(lensvec(l,sid(c)),dim=0) for c in POOLC]) for l in LG},
      "J-lens (paper)":{l:torch.stack([F.normalize(lensvec_paper(l,sid(c)),dim=0) for c in POOLC]) for l in LG},
      "probe":{l:torch.stack([F.normalize(PROBE[c][l],dim=0) for c in POOLC]) for l in LG},
      "logit lens":{l:torch.stack([F.normalize(uvec(sid(c)),dim=0) for c in POOLC]) for l in LG},
      "random directions (chance)":{l:F.normalize(torch.randn(len(POOLC),DM,generator=torch.Generator(device=dev).manual_seed(7),device=dev),dim=1) for l in LG}}
# the prompt set, built once so the centring mean is computed over exactly the prompts that are scored
PROMPTS=[]
for i,c in enumerate(POOLC):
    if c not in CAPOF: continue
    for ti,(tl,tpl) in enumerate(PRESENT):
        if "{curr}" in tpl and c not in UNIQUE_CUR: continue
        PROMPTS.append(("present",c,None,tpl.format(curr=CUROF.get(c,""),cap=CAPOF[c]),(tl,CUE_NAME[ti])))
    other=POOLC[(i+len(POOLC)//2)%len(POOLC)]
    if other!=c and other in CAPOF:
        for tpl in DISTRACT: PROMPTS.append(("distractor",other,c,tpl.format(other=other,cap=CAPOF[c]),("distractor","distractor")))
for tpl in ABSENT: PROMPTS.append(("absent",None,None,tpl,("absent","absent")))
H_LAST={p:cache_all(encode(p),LG) for _,_,_,p,_ in PROMPTS}
MEAN={l:torch.stack([H_LAST[p][l][-1].float() for _,_,_,p,_ in PROMPTS]).mean(0) for l in LG}
def scores_at(p):
    h=H_LAST[p]; return {k:{l:(D[l]@F.normalize(h[l][-1].float()-MEAN[l],dim=0)) for l in LG} for k,D in dirs.items()}
rows=[]; counts={"present two-step":0,"present one-step":0,"distractor":0,"absent":0}
for kind,asked,mentioned,p,(tl,cue) in PROMPTS:
    counts[kind if kind!="present" else f"present {tl}"]+=1; S=scores_at(p)
    for k in dirs:
        for l in LG:
            s=S[k][l]
            if kind=="present": rows.append(dict(kind=kind,template=tl,cue=cue,country=asked,direction=k,layer=l,rank=int((s>s[POOLC.index(asked)]).sum()),top=float(s.max())))
            elif kind=="distractor": rows.append(dict(kind=kind,country=asked,mentioned=mentioned,direction=k,layer=l,rank=int((s>s[POOLC.index(asked)]).sum()),mentioned_beats=int(s[POOLC.index(mentioned)]>s[POOLC.index(asked)]),top=float(s.max())))
            else: rows.append(dict(kind=kind,direction=k,layer=l,top=float(s.max())))
rows_csv("e12",rows)
print(f"E12 | present {counts['present two-step']} two-step + {counts['present one-step']} one-step, {counts['distractor']} distractor, {counts['absent']} absent prompts | {len(POOLC)} candidates | headline layer L{LH}; curve over {LG[0]}-{LG[-1]}\n")
B=CONFIG["bootstrap_B"]; rng=np.random.default_rng(CONFIG["seed"])
def country_boot(rs):                    # 95% interval on top-1 by resampling countries (prompts of one country stay together)
    by={}
    for r in rs: by.setdefault(r["country"],[]).append(int(r["rank"]==0))
    cs=list(by); 
    if not cs: return (float("nan"),float("nan"))
    v=[np.mean(sum((by[cs[i]] for i in rng.integers(0,len(cs),len(cs))),[])) for _ in range(B)]
    return float(np.percentile(v,2.5)),float(np.percentile(v,97.5))
sel=lambda k,kind,l,**kw:[r for r in rows if r["kind"]==kind and r["direction"]==k and r["layer"]==l and all(r.get(a)==b for a,b in kw.items())]
print(f"  at L{LH} (one row per prompt)")
print(f"  {'direction':26s} {'two-step top-1 [95% by country]':>32s} {'MRR':>6s} {'n':>4s}  {'one-step top-1':>14s}   {'distractor: mentioned beats asked':>33s}   {'absent: median top cosine':>25s}")
out={}
for k in dirs:
    p=sel(k,"present",LH,template="two-step"); p1=sel(k,"present",LH,template="one-step"); d=sel(k,"distractor",LH); a=sel(k,"absent",LH)
    ranks=np.array([r["rank"] for r in p]); top1=float((ranks==0).mean()); mrr=float((1/(ranks+1)).mean()); lo,hi=country_boot(p)
    r1=np.array([r["rank"] for r in p1]); t1o=float((r1==0).mean()) if len(r1) else float("nan"); mo=float((1/(r1+1)).mean()) if len(r1) else float("nan")
    fa=float(np.mean([r["mentioned_beats"] for r in d])) if d else float("nan"); at=float(np.median([r["top"] for r in a]))
    per_cue={cue:dict(top1=float(np.mean([r["rank"]==0 for r in p if r["cue"]==cue])),mrr=float(np.mean([1/(r["rank"]+1) for r in p if r["cue"]==cue])),n=sum(r["cue"]==cue for r in p))
             for cue in sorted({r["cue"] for r in p})}
    curve={int(l):float(np.mean([r["rank"]==0 for r in sel(k,"present",l,template="two-step")])) for l in LG}
    pp=[r for r in rows if r["kind"]=="present" and r["direction"]==k and r["template"]=="two-step"]; pd=[r for r in rows if r["kind"]=="distractor" and r["direction"]==k]
    pooled=dict(top1=float(np.mean([r["rank"]==0 for r in pp])),mrr=float(np.mean([1/(r["rank"]+1) for r in pp])),false_attribution=float(np.mean([r["mentioned_beats"] for r in pd])) if pd else float("nan"),rows=len(pp))
    print(f"  {k:26s} {100*top1:10.1f}% [{100*lo:4.0f},{100*hi:4.0f}]{'':12s} {mrr:6.3f} {len(ranks):4d}  {100*t1o:13.1f}%   {100*fa:32.1f}%   {at:25.3f}")
    out[k]=dict(layer=int(LH),top1=top1,top1_ci_country=[lo,hi],mrr=mrr,median_rank=float(np.median(ranks)),n=int(len(ranks)),n_countries=len({r["country"] for r in p}),
                per_cue=per_cue,one_step_top1=t1o,one_step_mrr=mo,one_step_n=int(len(r1)),false_attribution=fa,absent_top=at,
                top1_by_layer=curve,pooled_over_layers=pooled)
print("\n  two-step top-1 per cue at the headline layer, and by layer (curve):")
for k in dirs:
    print(f"    {k:26s} "+"  ".join(f"{c}: {100*v['top1']:.0f}% (n={v['n']})" for c,v in out[k]["per_cue"].items())+"  | "+" ".join(f"L{l}:{100*v:.0f}" for l,v in out[k]["top1_by_layer"].items()))
print("  pooled over mid-band layers (not independent rows; shown for reference only): "+" | ".join(f"{k}: {100*out[k]['pooled_over_layers']['top1']:.1f}%" for k in dirs))
print("  headline: two-step prompts at the peak layer; the one-step template is reported for completeness (its country is the output, not an intermediate)")
log("e12",out)

print("pre-registered reading rules for E12: ANALYSIS_PLAN.json")

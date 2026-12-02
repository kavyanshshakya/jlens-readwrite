# 10. Representation probes
# Probe for each country = mean final-position residual over six prompts (two cues x three questions) minus the
# grand mean over countries. Used by E7 (direction comparison) and E13 (the Figure 16 split). Cheap: one forward per prompt.
import numpy as np, torch, torch.nn.functional as F
CUES=["the country whose capital is {cap}","the country whose largest cities include {cap}"]
QS=["The currency used in {cue} is the","The main language spoken in {cue} is","{cue} is on the continent of"]
def _capitalize(s): return s[0].upper()+s[1:]
def probe_prompts(cap): return [_capitalize(q.format(cue=c.format(cap=cap))) for c in CUES for q in QS]
# 1. probes
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]
CAP_OF={p[1]:p[0] for p in POOL}
COUNTRIES=sorted({it["ctry"] for it in ITEMS}|{it["actry"] for it in ITEMS})     # sources and targets
H={}
for ctry in COUNTRIES:
    acc={l:[] for l in BAND}
    for p in probe_prompts(CAP_OF[ctry]):
        ids=encode(p); c=cache_all(ids,BAND)
        for l in BAND: acc[l].append(c[l][-1].float())
    H[ctry]={l:torch.stack(acc[l]).mean(0) for l in BAND}
print(f"probes for {len(COUNTRIES)} countries (sources and targets), {len(probe_prompts('x'))} prompts each")
grand={l:torch.stack([H[c][l] for c in H]).mean(0) for l in BAND}
PROBE={c:{l:H[c][l]-grand[l] for l in BAND} for c in H}

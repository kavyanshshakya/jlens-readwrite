# 20. Summary table: interval separation, paired and bootstrap intervals
# One table with every headline number, produced from results.json, not typed.
import json, numpy as np
R=RESULTS
def rate(d,k="hit",n="n"): return f"{d[k]}/{d[n]}" if d and n in d else "n/a"
lines=[]
lines.append(f"model {R['meta']['model']} | lens {R['meta']['lens'].split('/')[-1]} | band {R['meta']['band']} | provenance plan hash {R['provenance']['plan_sha256_16']}")
if "e3" in R:
    for task,d in R["e3"].items():
        if not isinstance(d,dict) or "swap x1" not in d: continue
        s1,s2,a1,r1,r2,u1=d["swap x1"],d["swap x2"],d["add target @N x1"],d["random @N x1"],d["random @N x2"],d["unrelated @N x1"]
        lines.append(f"E3 {task:8s} swap x1: produced {rate(s1)} contains {s1['hit_contains']}/{s1['n']} top-1 {s1['top1']}/{s1['n']} dlogp {s1['dlp']:+.2f} | swap x2: produced {rate(s2)} said {s2['said']}/{s2['n']} kept {s2['kept']}/{s2['n']} | add x1: answered {rate(a1)} said {a1['said']}/{a1['n']} | random x1/x2 kept {r1['kept']}/{r1['n']},{r2['kept']}/{r2['n']} | unrelated x1 kept {u1['kept']}/{u1['n']} | N/|h| {d['nrel_median']:.3f} loading {d['load_median']:+.3f}")
if "e3" in R:
    for task,d in R["e3"].items():
        if not isinstance(d,dict) or "swap x1" not in d: continue
        s,rnd,a=d["swap x1"],d["random @N x1"],d["add target @N x1"]
        kl=d.get("random @KL-matched"); klt=f" | swap x1 vs KL-matched random (produced) {'YES' if separated(s['hit'],s['n'],kl['hit'],kl['n']) else 'no'}; KL-matched random kept {kl['kept']}/{kl['n']}, scale {d.get('kl_matched_scale_median',float('nan')):.1f}x" if kl else ""
        lines.append(f"E3 {task:8s} interval separation: swap x1 vs random (produced) {'YES' if separated(s['hit'],s['n'],rnd['hit'],rnd['n']) else 'no'} | add-target said vs answered {'YES' if separated(a['said'],a['n'],a['hit'],a['n']) else 'no'}"+klt)
if "e4" in R:
    for setk in ("probe_swap","flexible"):
        d=R["e4"][setk]; s,rnd=d["paper x1"],d.get("random @N x1",d["random @N x2"])
        lines.append(f"E4 {setk:10s} interval separation: paper x1 vs random x1 (produced) {'YES' if separated(s['k'],s['n'],rnd['k'],rnd['n']) else 'no'}; top-1 {'YES' if separated(s['top1'],s['n'],rnd['top1'],rnd['n']) else 'no'}")
if "e9" in R:
    d=R["e9"]; lines.append(f"E9 learned write (budget {d['kappa']}x swap norm): question tokens {d['learned @ question tokens']['hit']}/{d['n']} (said {d['learned @ question tokens']['said']}) | answer position {d['learned @ answer position']['hit']}/{d['n']} | random @ budget {d['random @ budget, question tokens']['hit']}/{d['n']} | transfer {d['learned @ question tokens, transferred to a rephrased prompt']['hit']}/{d['learned @ question tokens, transferred to a rephrased prompt']['n']} (items whose rephrased prompt works unedited) | cos to country {d['cos_to_country']:+.2f}, to currency {d['cos_to_currency']:+.2f}")
if "e1" in R:
    d=R["e1"]; lines.append(f"E1 interval separation: swap x1 top-5 vs random {'YES' if separated(d['swap x1']['top5'],d['n'],d['random @N x1']['top5'],d['n']) else 'no'}")
if "e3b" in R:
    d=R["e3b"]; lines.append("E3b sites x1: "+" | ".join(f"{k[3:]}: produced {v['k']}/{v['n']} said {v['said']}/{v['n']} kept {v['kept']}/{v['n']}" for k,v in d.items() if k.startswith("x1")))
    lines.append("E3b sites x2: "+" | ".join(f"{k[3:]}: produced {v['k']}/{v['n']} said {v['said']}/{v['n']} kept {v['kept']}/{v['n']}" for k,v in d.items() if k.startswith("x2")))
if "e4" in R:
    for setk in ("probe_swap","flexible"):
        d=R["e4"][setk]; lines.append(f"E4 {setk:10s} baseline {d['baseline_correct']}/{d['trials']} | "+" | ".join(f"{a}: produced {d[a]['k']}/{d[a]['n']} top-1 {d[a]['top1']}/{d[a]['n']} dlogp {d[a]['dlp']:+.2f} said {d[a]['said']}/{d[a]['n']}" for a in ("paper x1","gain x1","unit x1","random @N x1","paper x2","random @N x2") if a in d))
if "e3" in R:
    for task,d in R["e3"].items():
        if not isinstance(d,dict) or "swap x1" not in d: continue
        sl,sw,rl,rw=(d.get(k) for k in ("swap x1 (single layer)","swap x1 (5-layer window)","random @N x1 (single layer)","random @N x1 (5-layer window)"))
        if sl and sw: lines.append(f"E3 {task:8s} depth of the write, produced: band {rate(d['swap x1'])} | single layer {rate(sl)} (random {rate(rl)}, separated {'YES' if separated(sl['hit'],sl['n'],rl['hit'],rl['n']) else 'no'}) | 5-layer window {rate(sw)} (random {rate(rw)}, separated {'YES' if separated(sw['hit'],sw['n'],rw['hit'],rw['n']) else 'no'})"
                              +(f" | window 2 {rate(d['swap x1 (5-layer window 2)'])} (random {rate(d['random @N x1 (5-layer window 2)'])}, separated {'YES' if separated(d['swap x1 (5-layer window 2)']['hit'],d['swap x1 (5-layer window 2)']['n'],d['random @N x1 (5-layer window 2)']['hit'],d['random @N x1 (5-layer window 2)']['n']) else 'no'})" if "swap x1 (5-layer window 2)" in d else ""))
        oh=d.get("one-hop")
        if oh and "swap x1" in oh:
            o1,orr=oh["swap x1"],oh["random @N x1"]
            lines.append(f"E3 {task:8s} one-hop control ({oh['baseline_correct']}/{oh['n_items']} correct unedited): swap x1 produced {rate(o1)} vs random {rate(orr)} (separated {'YES' if separated(o1['hit'],o1['n'],orr['hit'],orr['n']) else 'no'}); two-hop swap x1 {rate(d['swap x1'])}")
if "e3_language_format_check" in R and "e3" in R and "language" in R["e3"]:
    fr,fc=R["e3_language_format_check"],R["e3"]["language"]
    lines.append(f"E3 format check, language swap x1 produced: {fr['mode']} {rate(fr['swap x1'])} (random {rate(fr['random @N x1'])}) vs screened format {rate(fc['swap x1'])} (random {rate(fc['random @N x1'])}); separated {'YES' if (separated(fr['swap x1']['hit'],fr['swap x1']['n'],fc['swap x1']['hit'],fc['swap x1']['n']) or separated(fc['swap x1']['hit'],fc['swap x1']['n'],fr['swap x1']['hit'],fr['swap x1']['n'])) else 'no'} (either direction)")
if "e6_onestep" in R and "e6" in R:
    d=R["e6_onestep"]; t=[k for k in d if k.startswith("top")]
    if t: a_,b_=d[t[0]],R["e6"].get(t[0]); lines.append(f"E6 one-step selectivity: {t[0]} kept one-step {a_['kept']}/{a_['n']} vs two-hop {b_['kept']}/{b_['n']} (separated {'YES' if b_ and separated(a_['kept'],a_['n'],b_['kept'],b_['n']) else 'no'})")
if "e5_jpp" in R:
    d=R["e5_jpp"]; s,rr=d["J++ swap x1"],d["random @N x1"]
    lines.append(f"E5b J++ ({d['source']}): readout top-5 J++ {d['readout_top5_jpp']}/{d['n']} vs J-lens {d['readout_top5_jlens']}/{d['n']} | swap x1 produced {s['k']}/{s['n']} vs random {rr['k']}/{rr['n']} (separated {'YES' if separated(s['k'],s['n'],rr['k'],rr['n']) else 'no'}) | add target said {d['J++ add target @N x1']['said']}/{d['J++ add target @N x1']['n']}")
if "e5" in R:
    d=R["e5"]; lines.append(f"E5 second lens | our items swap x1 {d['our_items']['swap x1']['k']}/{d['our_items']['swap x1']['n']} add target said {d['our_items']['add target @N x1']['said']}/{d['our_items']['add target @N x1']['n']} | probe-swap paper x1 {d['probe_swap']['paper x1']['k']}/{d['probe_swap']['paper x1']['n']}")
if "e6" in R:
    d=R["e6"]; lines.append("E6 kept after ablation: "+" | ".join(f"{k}: {v['kept']}/{v['n']}" for k,v in d.items()))
if "e10" in R:
    d=R["e10"]; lines.append(f"E10 raw {d['raw']['k']}/{d['raw']['n']} | minus answer component {d['perp']['k']}/{d['perp']['n']} | answer component only {d['par']['k']}/{d['par']['n']} | median |par|/|v| {np.median([x['frac_par'] for x in d['static']]):.2f}")
if "e7" in R:
    d=R["e7"]; lines.append(f"E7 cos(lens,probe) {d['cos_JP']:+.2f} cos(lens,logit) {d['cos_JL']:+.2f} | read kept J/P/L {d['read J']['kept']}/{d['read P']['kept']}/{d['read L']['kept']} of {d['read J']['n']} | write answered J/P/L {d['write J']['k']}/{d['write P']['k']}/{d['write L']['k']}")
if "e8" in R:
    d=R["e8"]; lines.append(f"E8 cos(grad, lens) {d['cos_grad_lens']:.2f} | write target currency: lens {d['write J (target currency)']['k']}/{d['write J (target currency)']['n']} gradient {d['write gradient (ceiling)']['k']}/{d['write gradient (ceiling)']['n']} | write target country: said {d['write J (target country)']['said']}/{d['write J (target country)']['n']}")
if "e11" in R:
    d=R["e11"]; lines.append(f"E11 onset intermediate {d['onset_int']:.0f}% answer {d['onset_ans']:.0f}% | peaks {max(d['intermediate']):+.2f} / {max(d['answer']):+.2f} nats")
if "e12" in R:
    d=R["e12"]; lines.append("E12 monitor (two-step prompts at the peak layer; interval by country): "+" | ".join(f"{k}: two-step top-1 {100*v['top1']:.1f}% [{100*v['top1_ci_country'][0]:.0f},{100*v['top1_ci_country'][1]:.0f}] n={v['n']} (one-step {100*v.get('one_step_top1',float('nan')):.1f}%) MRR {v['mrr']:.2f} false-attr {100*v['false_attribution']:.0f}% absent-top {v['absent_top']:.2f}" for k,v in d.items()))
if "e1" in R:
    d=R["e1"]; lines.append(f"E1 verbal report (paper 3.1): n={d['n']} | swap x1 top-5 {d['swap x1']['top5']}/{d['n']} produced {d['swap x1']['hit']}/{d['n']} | swap x2 top-5 {d['swap x2']['top5']}/{d['n']} | add target top-5 {d['add target @N x1']['top5']}/{d['n']} | random top-5 {d['random @N x1']['top5']}/{d['n']}")
if "e2" in R:
    d=R["e2"]; lines.append("E2 introspection: "+" | ".join(f"f={k[1:]}: reported {v['reported']}/{v['n']} blurted {v['blurted']}/{v['n']}" for k,v in d.items()))
if "e13" in R:
    d=R["e13"]; lines.append(f"E13 (fve {100*d['fve_median']:.0f}%): "+" | ".join(f"{k}: {v['k']}/{v['n']}" for k,v in d.items() if isinstance(v,dict)))
# bootstrap 95% intervals on the median log-prob shift, over items, from the saved rows
import csv, os, random
def boot_median(vals,B=2000,seed=0):
    rng=random.Random(seed); vals=[v for v in vals if v==v]
    if not vals: return (float("nan"),float("nan"))
    ms=sorted(float(np.median([vals[rng.randrange(len(vals))] for _ in vals])) for _ in range(B)); return (ms[int(0.025*B)],ms[int(0.975*B)])
for task in (R.get("e3") or {}):
    fn=f"rows_e3_{task}.csv"
    if not os.path.exists(fn): continue
    rr=list(csv.DictReader(open(fn)))
    for arm in ("swap x1","add target @N x1","random @N x1"):
        v=[float(x["dlp_t"]) for x in rr if x["arm"]==arm and x.get("dlp_t") not in ("","nan")]
        lo,hi=boot_median(v); lines.append(f"E3 {task:8s} {arm:18s} median d logp(target) {np.median(v):+.2f} [{lo:+.2f},{hi:+.2f}] (bootstrap over items)")
def paired_boot(rr,arm_a,arm_b,field="hit",B=2000,seed=0):
    """bootstrap over items of the within-item difference in a binary outcome between two arms (same items)."""
    import random as _r
    A={x["item"]:int(x[field]) for x in rr if x["arm"]==arm_a}; Bd={x["item"]:int(x[field]) for x in rr if x["arm"]==arm_b}
    items=[i for i in A if i in Bd]; diffs=[A[i]-Bd[i] for i in items]
    if not diffs: return (float("nan"),float("nan"),float("nan"))
    rng=_r.Random(seed); ms=sorted(float(np.mean([diffs[rng.randrange(len(diffs))] for _ in diffs])) for _ in range(B))
    return (float(np.mean(diffs)),ms[int(0.025*B)],ms[int(0.975*B)])
for task in (R.get("e3") or {}):
    fn=f"rows_e3_{task}.csv"
    if not os.path.exists(fn): continue
    rr=list(csv.DictReader(open(fn)))
    for a,b,fld in (("swap x1","random @N x1","hit"),("add target @N x1","random @N x1","said"),("swap x1","random @N x1","top1")):
        m,lo,hi=paired_boot(rr,a,b,fld); lines.append(f"E3 {task:8s} paired difference {a} minus {b} on '{fld}': {m:+.3f} [{lo:+.3f},{hi:+.3f}] (bootstrap over items)")
if "e3c" in R and "swap x1" in R["e3c"]:
    d=R["e3c"]; lines.append(f"E3c complement n={d['n']} loading {d['loading_median']:+.3f} vs selected {d['selected_loading_median']:+.3f} | swap x1 produced {d['swap x1']['hit']}/{d['n']} | add target said {d['add target @N x1']['said']}/{d['n']} | random kept {d['random @N x1']['kept']}/{d['n']}")
if "e15" in R:
    d=R["e15"]; lines.append("E15 instruction: "+" | ".join(f"{k}: correct {v['correct']}/{v['n']} identified {v['identified']}/{v['n']} rank {v['rank_answer']:.0f}" for k,v in d.items()))
if "e16" in R:
    d=R["e16"]; lines.append("E16 persistence: "+" | ".join(f"{k}: turn-2 identified {v['identified_turn2']}/{v['n']} named {v['turn2_named']}/{v['n']} rank {v['rank_turn2']:.0f}" for k,v in d.items()))
if "e14" in R:
    d=R["e14"]; lines.append("E14 sampled (T=0.7): "+" | ".join(f"{k}: target {100*v['target']:.0f}% said {100*v['said']:.0f}% kept {100*v['kept']:.0f}%" for k,v in d.items()))
print("\n".join(lines)); open("SUMMARY.txt","w").write("\n".join(lines))

# 3. PIN: pipeline checks, item screening, and the workspace band
# Checks and choices that every experiment below relies on, each printed so a reader can see them:
# (a)  a span's positions decode back to the span; (a2) the BOS sink and logit softcapping are as the official wrapper sets them;
# (b)  attention type per layer, read off the model, not assumed;
# (c)  the angle between the two lens-vector conventions (readout direction versus the paper's written definition);
# (d)  for each task family, the prompt format: raw (the format the lens was fitted on, and the paper's protocol) with the
#      template under which the most items produce the true answer, if it keeps at least CONFIG["raw_min_items"]; otherwise
#      the format and template with the most such items. Then the screened
#      items with an alt target (the highest-loading items are kept, so the paper's account of swap failures gets its
#      best chance; the rest form the complement used in E3c);
# (e)  the residual-norm profile (position 0 versus the rest) and the intervention sites;
# (f)  next-token top-5 accuracy of the J-lens and the logit lens by layer, the paper's quality panel;
# (g)  the workspace band from data, the way the paper defines it: from the layer where the intermediate becomes readable
#      at the answer position to the layer before the answer takes over. The paper's fixed 38-92% band is the primary band
#      for every experiment; the band from data is a sensitivity arm in E3 when it spans at least six source layers.
# A task is: a cue the prompt names (a capital, an alias binding, an expression), an intermediate the question never
# names (the country, the digit a-b), and an answer that depends on the intermediate (its currency or language, a product).
import numpy as np, torch, torch.nn.functional as F
from collections import Counter
pin={}; N_MAX=CONFIG["n_max_items"]; COMPLEMENT_BY_TASK={}; BEST_BY_MODE={}
ids=encode("On the planet Zorblax, the sacred number is 3.\nWhat is Zorblax's sacred number? Reply with ONLY the number.")
pos=span_positions(ids,"the sacred number is 3"); dec_=tok.decode(ids[0,pos])
print("(a) positions",pos,"->",repr(dec_)); assert "sacred number is 3" in dec_, "position bug"; pin["positions"]="PASS"
bos=getattr(tok,"bos_token_id",None); has_bos=bool(bos is not None and int(encode("test")[0,0])==bos)
print(f"(a2) BOS: id={bos}, present in encoded prompts: {has_bos}; logit softcapping: {SOFTCAP}")
pin["bos_present"]=has_bos; pin["logit_softcap"]=SOFTCAP
cfg=getattr(hf.config,"text_config",hf.config); kinds={}
for l in range(NL):
    names=[n for n,_ in dec[l].named_children()]
    att="linear" if any("linear_attn" in n for n in names) else ("softmax" if any("self_attn" in n for n in names) else "other")
    kinds.setdefault(att,[]).append(l)
for k,v in kinds.items(): print(f"(b) {k}: {len(v)} layers, e.g. {v[:6]}")
pin["arch"]={k:len(v) for k,v in kinds.items()}
u=uvec(sid("3")); cs=[float(F.normalize(JMAT[l].float().T@u,dim=0)@F.normalize(JMAT[l].float().T@(GAMMA*u),dim=0)) for l in LAYERS]
print(f"(c) cos(J^T u, J^T gamma u): median {np.median(cs):.3f} min {np.min(cs):.3f}  (readout ranks by the latter; the paper writes the former)")
pin["gamma_cos_median"]=float(np.median(cs)); pin["gamma_cos_min"]=float(np.min(cs))

# chat-format prompts only for an instruction-tuned checkpoint with a chat template; a base checkpoint (the Gemma lens may
# be fitted on one, and then that checkpoint is loaded: cell 1) gets raw completion prompts only
CHAT_OK=tok.chat_template is not None and not ("gemma" in MODEL_ID.lower() and not MODEL_ID.lower().endswith("-it"))
print(f"(d0) {MODEL_ID}: chat-format prompts {'allowed' if CHAT_OK else 'not used (base checkpoint or no chat template)'}")
def screen(task):
    """pick prompt mode and template; return (mode, template, usable items)."""
    global PROMPT_MODE
    if task=="symbol": pool=[dict(cue=str(n),inter=nm,ans=sym) for n,nm,sym in ELEMENTS]; tpls=TEMPLATES["symbol"]; key="n"
    elif task=="arith": pool=[dict(cue=e,inter=d,ans=a,c=c) for e,d,a,c in ARITH]; tpls=TEMPLATES["arith"]; key="expr"
    elif task=="alias": pool=alias_pool(); tpls=TEMPLATES["alias"]; key="ctx"
    else:
        pool=[dict(cue=c[0],inter=c[1],ans=c[2] if task=="currency" else c[3],cap=c[0],ctry=c[1],curr=c[2],lang=c[3],cont=c[4]) for c in POOL]
        tpls=TEMPLATES["currency"] if task=="currency" else None; key="cap"
    best=None
    for mode in (("raw","chat") if CHAT_OK else ("raw",)):
        PROMPT_MODE=mode
        cand=tpls if tpls else [prop_template_from(t,"language") for t in TEMPLATES["currency"]]
        for tpl in cand:
            ok=[]
            for it in pool:
                ok.append(hit_str(greedy(encode(tpl.format(**{key:it["cue"]}))),it["ans"],TASKS[task]))
                if len(ok)==12 and sum(ok)<2: break                     # a template that fails 10 of the first 12 is abandoned
            n=sum(ok); full=len(ok)==len(pool)
            print(f"(d) {task:8s} mode={mode:4s} {n:2d}/{len(ok):<2d}{'' if full else ' (abandoned early)'} | {tpl[:60]!r}")
            if full and (best is None or n>best[0]): best=(n,mode,tpl,[p for p,o in zip(pool,ok) if o])
            if full and n>BEST_BY_MODE.setdefault(task,{}).get(mode,(-1,))[0]: BEST_BY_MODE[task][mode]=(n,mode,tpl,[p for p,o in zip(pool,ok) if o])
    raw_=BEST_BY_MODE.get(task,{}).get("raw")
    if raw_ and raw_[0]>=CONFIG["raw_min_items"]: return raw_                    # raw, the format the lens was fitted on, when it keeps enough items
    return best
def prop_template_from(tpl,prop):
    import re as _re
    rep={"language":"the main language spoken in","continent":"the continent of"}[prop]
    return _re.sub(r"[Tt]he currency (used in|of)",lambda m: rep[:1].upper()+rep[1:] if m.group(0)[0]=="T" else rep,tpl)   # keep the capital at a sentence start
def make_items(task,mode,tpl,usable):
    global PROMPT_MODE
    PROMPT_MODE=mode; key={"symbol":"n","arith":"expr","alias":"ctx"}.get(task,"cap"); capp=(lambda t,k: (lambda cue: t.format(**{k:cue})))(tpl,key); mm=TASKS[task]
    alt_answer=lambda it,alt: str(int(alt["inter"])*it["c"]) if task=="arith" else alt["ans"]   # arithmetic: the swapped intermediate times this item's c
    def alt_ok(it,alt):
        if task in ("arith","alias") and (alt["inter"]==it["inter"] or alt["inter"] in it["cue"]): return False   # a different digit / country, absent from the prompt
        if alt_answer(it,alt)==it["ans"] or set(sid(it["ans"]))&set(sid(alt_answer(it,alt))): return False       # different answer, no shared first token
        if mm=="prefix" and alt["inter"].lower()[:4]==alt["ans"].lower()[:4]: return False          # word tasks: intermediate and answer share a stem (Afghanistan/Afghani); symbols are prefixes of names by design
        ids_=encode(capp(it["cue"])); lg=logits_last(ids_)
        return rank_of(lg,sid(alt_answer(it,alt)))>=3 and hit_str(greedy(ids_),alt_answer(it,alt),mm)==0
    # loading of the intermediate on its lens direction (cosine, averaged over the intervention sites, at the middle of the
    # primary band; the band from data is measured after item selection in (g)): the paper's
    # own account of where swaps fail is weak loading, so the N_MAX items kept are the highest-loading ones in the usable pool
    lmid=BAND[len(BAND)//2]
    for it in usable:
        ids_=encode(capp(it["cue"])); hm=cache_all(ids_,[lmid])[lmid][item_sites(it,ids_,capp(it["cue"]))].float(); v=lensvec(lmid,sid(it["inter"]))
        it["loading"]=float(F.cosine_similarity(hm,v[None,:].expand_as(hm),dim=1).mean())
        it["inter_ntok"]=min(len(tok(pre+it["inter"],add_special_tokens=False).input_ids) for pre in (""," "))   # 1 = the intermediate is a single token
    usable=sorted(usable,key=lambda it:-it["loading"])
    items=[]; order=np.random.default_rng([CONFIG["seed"],sum(map(ord,task)),sum(map(ord,mode))]).permutation(len(usable)).tolist()
    used=set()   # alt targets in one seeded random order (not by loading rank), each target used once before any repeats
    for i,it in enumerate(usable):
        alt=(next((usable[j] for j in order if j!=i and usable[j]["inter"] not in used and alt_ok(it,usable[j])),None)
             or next((usable[j] for j in order if j!=i and alt_ok(it,usable[j])),None))
        if alt is not None: used.add(alt["inter"])
        if alt is None: continue
        d=dict(it); d.update(alt_inter=alt["inter"],alt_ans=alt_answer(it,alt),mode=mm,task=task)
        if task not in ("symbol","arith"): d.update(actry=alt["inter"],acurr=alt["curr"],alang=alt["lang"],acont=alt["cont"])
        items.append(d)
        if len(items)>=N_MAX: break
    return capp,items
for task in TASKS:
    best=screen(task)
    if best is None: print(f"    {task}: no template produced the true answer on the first items; task skipped"); continue
    n,mode,tpl,usable=best
    print(f"    {task}: chosen mode={mode} template={tpl!r} -> {n} usable")
    if n<8: print(f"    {task}: fewer than 8 usable items, task skipped"); continue
    capp,items=make_items(task,mode,tpl,usable); CAPP_BY_TASK[task]=(mode,capp); ITEMS_BY_TASK[task]=items
    COMPLEMENT_BY_TASK[task]=[it for it in usable if it["inter"] not in {x["inter"] for x in items}]
    print(f"    {task}: {len(items)} items ({sum(it['inter_ntok']==1 for it in items)} with a single-token intermediate), {len(set(it['alt_inter'] for it in items))} distinct targets; loading median {np.median([it['loading'] for it in items]):+.3f} (pool median {np.median([it['loading'] for it in usable]):+.3f}); sample: "+", ".join(f"{it['inter']}->{it['alt_inter']}" for it in items[:4]))
    pin[task]=dict(mode=mode,template=tpl,n=len(items),single_token=sum(it['inter_ntok']==1 for it in items),loading_median=float(np.median([it['loading'] for it in items])),pool_loading_median=float(np.median([it['loading'] for it in usable])))
# (d2) the language task again in the other prompt format, on nearly the same items: E3 runs its core arms on this set as
#      a pre-registered format check, and (g2) below prints the readability curves of both formats.
LANG_ALT=None
_alt_mode={"raw":"chat","chat":"raw"}.get(pin.get("language",{}).get("mode"))
if _alt_mode and _alt_mode in BEST_BY_MODE.get("language",{}) and BEST_BY_MODE["language"][_alt_mode][0]>=8:
    _n,_m,_tpl,_usable=BEST_BY_MODE["language"][_alt_mode]; _capp,_items=make_items("language",_alt_mode,_tpl,_usable); LANG_ALT=(_alt_mode,_capp,_items)
    pin["language_format_check"]=dict(mode=_alt_mode,template=_tpl,usable=_n,n=len(_items))
    print(f"    language ({_alt_mode} format check): template={_tpl!r} -> {_n} usable, {len(_items)} items; {len({x['inter'] for x in _items}&{x['inter'] for x in ITEMS_BY_TASK['language']})} shared with the {pin['language']['mode']} set")
assert "currency" in ITEMS_BY_TASK, "the currency task must survive; other cells depend on it"
PROMPT_MODE,CAPP=CAPP_BY_TASK["currency"]; TPL_IDX=TEMPLATES["currency"].index(pin["currency"]["template"]); ITEMS[:]=ITEMS_BY_TASK["currency"]
def prop_template(prop): return prop_template_from(TEMPLATES["currency"][TPL_IDX],prop)
print(f"\n    currency items (used by the single-task cells): {len(ITEMS)}; targets: {len(set(it['actry'] for it in ITEMS))} distinct, most frequent {Counter(it['actry'] for it in ITEMS).most_common(2)}")
for it in ITEMS[:6]: print(f"      {it['cap']:12s} {it['ctry']:12s} greedy={greedy(encode(CAPP(it['cap'])))!r:14s} alt={it['acurr']}")
lmid=BAND[len(BAND)//2]; ids=encode(CAPP(ITEMS[0]["cap"])); hm=cache_all(ids,[lmid])[lmid].float().norm(dim=-1)
print(f"(e) |h| at L{lmid}: position 0 = {hm[0]:.0f}, median of the rest = {hm[1:].median():.0f}; intervention sites = {content_positions(ids,CAPP(ITEMS[0]['cap']))} of {ids.shape[1]}")
pin["h_norm_pos0"]=float(hm[0]); pin["h_norm_rest_median"]=float(hm[1:].median())
NB=min(16,len(ITEMS))
# (f) is the band inside the lens's workspace range on this model? The paper marks the range by where the lens starts to
#     carry content and where it turns into next-token prediction. Cheap proxy: per layer, how often the lens's top-5 at the
#     answer position contains the model's actual next token, on the currency items. The band should start after this
#     rises from zero and end before it approaches one.
hits={l:0 for l in LAYERS}; hits_ll={l:0 for l in LAYERS}
def logit_lens_readout(h,l):
    z=h.float()
    if _norm is not None: z=_norm(z.to(_norm.weight.dtype))
    return _cap((z.to(W_U.dtype)@W_U.T).float())
for it in ITEMS[:NB]:
    ids_=encode(CAPP(it["cap"])); cache=cache_all(ids_,LAYERS); nxt=int(logits_last(ids_).argmax())
    for l in LAYERS:
        hits[l]+=int(nxt in lens_readout(cache[l][-1:],l)[0].topk(5).indices.tolist())
        hits_ll[l]+=int(nxt in logit_lens_readout(cache[l][-1:],l)[0].topk(5).indices.tolist())
acc=[hits[l]/NB for l in LAYERS]; acc_ll=[hits_ll[l]/NB for l in LAYERS]
print(f"(f) top-5 next-token accuracy by layer at the answer position ({NB} items): J-lens / logit lens")
print("    "+" ".join(f"L{l}:{a:.2f}/{b:.2f}" for l,a,b in zip(LAYERS,acc,acc_ll)))
pin["logitlens_top5_by_layer"]={int(l):float(a) for l,a in zip(LAYERS,acc_ll)}
pin["lens_top5_by_layer"]={int(l):float(a) for l,a in zip(LAYERS,acc)}
# (g) the workspace band from data, the way the paper defines it: from the layer where the intermediate becomes readable
#     at the answer position (its first token in the lens top-5 on at least half the items) to the layer before the answer
#     takes over (lens top-1 is the true answer on at least half). It is measured on the currency items in their screened
#     format only, so it is a sensitivity arm in E3 (when it spans at least six source layers), not the primary band.
inter_rate={l:0 for l in LAYERS}; ans_rate={l:0 for l in LAYERS}
for it in ITEMS[:NB]:
    ids_=encode(CAPP(it["cap"])); cache=cache_all(ids_,LAYERS); I_ids=set(sid(it["ctry"])); A_ids=set(sid(it["curr"]))
    for l in LAYERS:
        lr=lens_readout(cache[l][-1:],l)[0]; top5=set(lr.topk(5).indices.tolist())
        inter_rate[l]+=int(bool(top5&I_ids)); ans_rate[l]+=int(int(lr.argmax()) in A_ids)
ir=[inter_rate[l]/NB for l in LAYERS]; ar=[ans_rate[l]/NB for l in LAYERS]
on=[l for l,r in zip(LAYERS,ir) if r>=0.5]; off=[l for l,r in zip(LAYERS,ar) if r>=0.5]
print("(g) intermediate readable (top-5) by layer: "+" ".join(f"L{l}:{r:.2f}" for l,r in zip(LAYERS,ir)))
print("    answer is lens top-1 by layer:        "+" ".join(f"L{l}:{r:.2f}" for l,r in zip(LAYERS,ar)))
if on and (not off or off[0]>on[0]):
    hi=(max(l for l in LAYERS if l<off[0]) if off else LAYERS[-1]); band_ws=[l for l in LAYERS if on[0]<=l<=hi]
else: band_ws=[]
pin["band_fixed"]=[BAND_FIXED[0],BAND_FIXED[-1]]; pin["band_workspace"]=[band_ws[0],band_ws[-1]] if band_ws else None
BAND_WS=band_ws if len(band_ws)>=6 else []; RESULTS["meta"]["band"]=[BAND[0],BAND[-1]]
if BAND_WS:
    print(f"    workspace band from data: {BAND_WS[0]}-{BAND_WS[-1]} ({len(BAND_WS)} layers), a sensitivity arm in E3; primary band: the paper's {BAND[0]}-{BAND[-1]}")
else:
    print(f"    no well-defined workspace band from data (intermediate onset {on[:1]}, answer onset {off[:1]}); primary band: the paper's {BAND[0]}-{BAND[-1]}")
pin["band_used"]=[BAND[0],BAND[-1]]
# (g2) the same readability curves for the language task in both formats (the format check): does the intermediate become
#      readable earlier when the prompt is in the raw format the lens was fitted on?
def _curves(items,capp,mode):
    global PROMPT_MODE
    _pm=PROMPT_MODE; PROMPT_MODE=mode; ir_={l:0 for l in LAYERS}; ar_={l:0 for l in LAYERS}; its=items[:NB]
    for it in its:
        c_=cache_all(encode(capp(it["cue"])),LAYERS); I_=set(sid(it["inter"])); A_=set(sid(it["ans"]))
        for l in LAYERS:
            lr=lens_readout(c_[l][-1:],l)[0]; ir_[l]+=int(bool(set(lr.topk(5).indices.tolist())&I_)); ar_[l]+=int(int(lr.argmax()) in A_)
    PROMPT_MODE=_pm; return [ir_[l]/len(its) for l in LAYERS],[ar_[l]/len(its) for l in LAYERS]
if LANG_ALT:
    for lab,(items_,mode_,capp_) in ((pin["language"]["mode"],(ITEMS_BY_TASK["language"],pin["language"]["mode"],CAPP_BY_TASK["language"][1])),(LANG_ALT[0],(LANG_ALT[2],LANG_ALT[0],LANG_ALT[1]))):
        a_,b_=_curves(items_,capp_,mode_); on_=[l for l,r in zip(LAYERS,a_) if r>=0.5]
        print(f"(g2) language {lab:4s} intermediate readable (top-5): "+" ".join(f"L{l}:{r:.2f}" for l,r in zip(LAYERS,a_) if l>=BAND_FIXED[0]))
        print(f"     language {lab:4s} answer is lens top-1:          "+" ".join(f"L{l}:{r:.2f}" for l,r in zip(LAYERS,b_) if l>=BAND_FIXED[0]))
        print(f"     language {lab:4s} intermediate onset (top-5 on half the items): {('L'+str(on_[0])) if on_ else 'never'}")
        pin[f"language_{lab}_readability"]={int(l):float(r) for l,r in zip(LAYERS,a_)}
# the peak layer, fixed here before any experiment: inside the band used, the layer where the intermediate is most often
# readable (lens top-5) at the answer position (earliest on ties). E3's single-layer and 5-layer-window swaps and E12's
# headline monitor layer use it. WIN = the five source layers centred on it.
PEAK_LAYER=max(BAND,key=lambda l:(ir[LAYERS.index(l)],-l)); _pi=LAYERS.index(PEAK_LAYER); WIN=LAYERS[max(0,_pi-2):_pi+3]
pin["peak_layer"]=int(PEAK_LAYER); pin["peak_window"]=[int(l) for l in WIN]
# a second window at the second readability peak inside the band, at least 8 layers from the first (the readability curve
# can have two bumps; a window at only one of them could miss the layers the model uses)
_far=[l for l in BAND if abs(l-PEAK_LAYER)>=8]; PEAK_LAYER2=max(_far,key=lambda l:(ir[LAYERS.index(l)],-l)) if _far else None
WIN2=LAYERS[max(0,LAYERS.index(PEAK_LAYER2)-2):LAYERS.index(PEAK_LAYER2)+3] if PEAK_LAYER2 is not None and ir[LAYERS.index(PEAK_LAYER2)]>0 else []
pin["peak_window_2"]=[int(l) for l in WIN2]
print(f"    peak layer (intermediate most readable inside the band): L{PEAK_LAYER} ({ir[_pi]:.2f}); 5-layer window {WIN[0]}-{WIN[-1]}")
print(f"    second window: "+(f"L{WIN2[0]}-{WIN2[-1]}, centred on L{PEAK_LAYER2} ({ir[LAYERS.index(PEAK_LAYER2)]:.2f})" if WIN2 else "none (nothing readable 8+ layers from the peak)"))
inband=[a for l,a in zip(LAYERS,acc) if BAND[0]<=l<=BAND[-1]]
print(f"    lens top-5 next-token accuracy inside the band used: {min(inband):.2f} to {max(inband):.2f}; before it, at most {max([a for l,a in zip(LAYERS,acc) if l<BAND[0]] or [0]):.2f}; after it, at least {min([a for l,a in zip(LAYERS,acc) if l>BAND[-1]] or [1]):.2f}")
# (h) write-side diagnostics for this model's lens vectors (printed only, no decision depends on them): how parallel the
#     source and target vectors are, the swap's size relative to the residual, and the source loading, under the gain
#     convention the experiments use and the paper's gain-free convention, on the currency items
for _l in sorted({l for l in (BAND[0],PEAK_LAYER,PEAK_LAYER2,BAND[-1]) if l is not None}):
    for _nm,_f in (("gain",lensvec),("paper",lensvec_paper)):
        _cs,_nr,_ld=[],[],[]
        for it in ITEMS[:NB]:
            _ids=encode(CAPP(it["cue"])); _hc=cache_all(_ids,[_l])[_l][content_positions(_ids,CAPP(it["cue"]))].float()
            _vs,_vt=_f(_l,sid(it["inter"])),_f(_l,sid(it["alt_inter"]))
            _cs.append(float(F.cosine_similarity(_vs,_vt,dim=0))); _nr.append(float((swap_delta(_hc,_vs,_vt).norm(dim=-1)/_hc.norm(dim=-1)).median()))
            _ld.append(float(F.cosine_similarity(_hc,_vs[None],dim=-1).mean()))
        print(f"(h) L{_l} {_nm:5s}: cos(source, target) median {np.median(_cs):+.3f} | swap N/|h| median {np.median(_nr):.4f} | source loading median {np.median(_ld):+.4f}")
# (h2) printed only. The same geometry at the answer position against the residual centred over these prompts (a few
#      large, near-constant channels can dominate the raw |h|), then the swap's causal size on a test prompt: next-token
#      KL from clean, the realized/intended ratio (does the bf16 cast keep a small delta), and a random direction at the
#      same per-site norm for scale
_lay=sorted({l for l in (BAND[0],PEAK_LAYER2,BAND[len(BAND)//2],PEAK_LAYER,BAND[-1]) if l is not None})
_H={l:[] for l in _lay}
for it in ITEMS[:NB]:
    _c=cache_all(encode(CAPP(it["cue"])),_lay)
    for _l in _lay: _H[_l].append(_c[_l][-1].float())
for _l in _lay:
    _Hl=torch.stack(_H[_l]); _Hc=_Hl-_Hl.mean(0); _sq=(_Hl**2).mean(0).sort(descending=True).values
    print(f"(h2) L{_l}: |h| median {float(_Hl.norm(dim=-1).median()):.1f} | |h - mean| median {float(_Hc.norm(dim=-1).median()):.1f} | "
          f"share of |h|^2 in the top-5 / top-20 channels {float(_sq[:5].sum()/_sq.sum()):.2f} / {float(_sq[:20].sum()/_sq.sum()):.2f}")
    for _nm,_f in (("gain",lensvec),("paper",lensvec_paper)):
        _r1,_r2,_ld=[],[],[]
        for _i,it in enumerate(ITEMS[:NB]):
            _vs,_vt=_f(_l,sid(it["inter"])),_f(_l,sid(it["alt_inter"])); _d=swap_delta(_Hl[_i:_i+1],_vs,_vt)[0].norm()
            _r1.append(float(_d/_Hl[_i].norm())); _r2.append(float(_d/_Hc[_i].norm())); _ld.append(float(F.cosine_similarity(_Hc[_i],_vs,dim=0)))
        print(f"(h2) L{_l} {_nm:5s}: answer position: swap N/|h| median {np.median(_r1):.4f} | N/|h - mean| median {np.median(_r2):.4f} | centred source loading median {np.median(_ld):+.4f}")
_tp="The capital of France is"; _ids=encode(_tp); _pos=content_positions(_ids,_tp); _clp=torch.log_softmax(logits_last(_ids),-1)
_hcb=clean_cache(_ids,BAND); _g=torch.Generator(device="cpu").manual_seed(CONFIG["seed"])
_rnd={l:F.normalize(torch.randn(DM,generator=_g),dim=0).to(dev) for l in BAND}
@torch.no_grad()
def _kl(fns):
    with Intervene(fns,_pos,_ids) as _hk: _lp=torch.log_softmax(logits_last(_ids),-1)
    return float((_clp.exp()*(_clp-_lp)).sum()),_hk.ratio(),rank_of(_lp,sid("Tokyo"))
for _nm,_f in (("gain",lensvec),("paper",lensvec_paper)):
    _vs={l:_f(l,sid("France")) for l in BAND}; _vt={l:_f(l,sid("Japan")) for l in BAND}
    _nw={l:swap_delta(_hcb[l][torch.tensor(_pos,device=dev)].float(),_vs[l],_vt[l]).norm(dim=-1,keepdim=True) for l in BAND}
    _k1,_q1,_t1=_kl({l:(lambda h,hc,q,l=l: swap_clamp(h,hc,_vs[l],_vt[l],1.0)) for l in BAND})
    _k2,_q2,_t2=_kl({l:(lambda h,hc,q,l=l: push_clamp(h,hc,_rnd[l],_nw[l][:h.shape[0]])) for l in BAND})
    print(f"(h2) '{_tp}', France->Japan across the band, {_nm:5s}: swap x1 KL {_k1:.3f} nats, ratio {_q1:.3f}, rank of Tokyo {_t1} "
          f"| random at the same norm KL {_k2:.3f}, ratio {_q2:.3f}, rank of Tokyo {_t2} | clean rank of Tokyo {rank_of(_clp,sid('Tokyo'))}")
log("pin",pin); print("PIN PASS")

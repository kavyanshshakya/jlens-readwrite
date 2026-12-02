# 2. Primitives and configuration
# Everything the experiments share. A bug lives in exactly one place and the test cell can find it.
#   encode            prompt -> token ids (plain completion or chat template; the PIN cell picks one per model)
#   sid / uvec        first-token ids of a word (bare, spaced, lowercase variants) and its mean unembedding row
#   lensvec           the direction the lens ranks token t along at layer l: J_l^T (gamma * u_t). lensvec_paper omits gamma
#                     (the paper's written definition, rows of W_U J). PIN measures the angle between the two.
#   span_positions    token positions of a span, found inside the encoded ids, never by offset arithmetic
#   lens_readout      lens logits through the verified path: W_U norm(J h)
#   greedy / score    the answer the model produces (four greedy tokens, no KV cache so hooks see every step), and one
#                     scorer that judges a trial three ways at once: produced answer, top-1 next token, log-prob shift
#   hit_str           string match on the produced answer; mode "prefix" (currency, language) or "exact" (numbers),
#                     and "contains" reported alongside (catches "bulgarian lev")
#   content_positions the sites we intervene on: the question's tokens plus the answer position, never position 0
#   Intervene         the one hook every intervention uses: caches the clean run first, hands each arm both the current
#                     and the clean residual, edits in fp32, casts once, logs realized/intended norm
#   swap_delta        the paper's coordinate swap, h + V(sigma(c) - c), as a delta (pinv coordinates); used for norms only
#   clamp_delta       set h's coordinates in span(D) to the clean coordinates plus an offset. Every write arm is a clamp,
#   swap_clamp        so applying it at every band layer holds one fixed displacement from the clean run instead of
#   push_clamp        re-swapping an already-swapped stream (which oscillates) or re-adding (which accumulates)
#   nn_omp            nonnegative OMP against the full lens dictionary (J-space component / remainder of a probe)
#   rows_csv          per-item rows written to disk for every experiment, so every number can be recomputed
#   wilson / med / n_bad  interval, nan-tolerant median, count of items whose forward pass overflowed
# Also the item pools (countries, elements) and prompt templates. Nothing here runs a forward pass except on demand.
import json, re, csv, time, numpy as np, torch, torch.nn.functional as F
from jlens import ActivationRecorder
dev=hf.device
dec=None
for _p in ("model.layers","model.language_model.layers","language_model.model.layers"):
    try:
        _o=hf
        for _q in _p.split("."): _o=getattr(_o,_q)
        dec=_o; break
    except Exception: pass
assert dec is not None, "decoder layer list not found"
NL=len(dec); DM=getattr(hf.config,"text_config",hf.config).hidden_size
LAYERS=list(lens.source_layers)
BAND_FIXED=sorted(l for l in LAYERS if 0.38*NL<=l<=0.92*NL)   # the paper's workspace range on Claude: the primary band
BAND=list(BAND_FIXED)                                           # the primary band; PIN (g) measures the band from data (BAND_WS) as a sensitivity arm
JMAT={l:lens.jacobians[l].to(dev) for l in LAYERS}
W_U=hf.get_output_embeddings().weight                        # [V,d] bf16
_norm=None
for _p in ("model.norm","model.language_model.norm"):
    try:
        _o=hf
        for _q in _p.split("."): _o=getattr(_o,_q)
        _norm=_o; break
    except Exception: pass
GAMMA=_norm.weight.detach().float().to(dev) if (_norm is not None and hasattr(_norm,"weight")) else torch.ones(DM,device=dev)
# Some RMSNorms scale by weight, others by (1 + weight) (Gemma, and zero-centred norms such as Qwen3.6's). Decide by
# measurement, not by class name: run the norm layer on random vectors and keep the convention that reproduces it.
if _norm is not None and hasattr(_norm,"weight"):
    with torch.no_grad():
        _x=torch.randn(16,DM,device=dev)
        _base=_x/torch.sqrt(_x.pow(2).mean(-1,keepdim=True)+float(getattr(_norm,"variance_epsilon",getattr(_norm,"eps",1e-6))))
        _out=_norm(_x.to(_norm.weight.dtype)).float()
        _err={k:float((_out-g[None,:]*_base).norm()/_out.norm()) for k,g in (("weight",GAMMA),("1 + weight",1.0+GAMMA))}
    if _err["1 + weight"]<_err["weight"]: GAMMA=1.0+GAMMA
    print(f"final norm scales by {min(_err,key=_err.get)} (relative error {min(_err.values()):.4f}; other convention {max(_err.values()):.4f})")
SOFTCAP=getattr(getattr(hf.config,"get_text_config",lambda: hf.config)(),"final_logit_softcapping",None)   # Gemma caps its logits; the official lens applies this after unembedding
def _cap(lg): return lg if SOFTCAP is None else SOFTCAP*torch.tanh(lg/SOFTCAP)
assert len(dec)==getattr(getattr(hf.config,"get_text_config",lambda: hf.config)(),"num_hidden_layers",len(dec)), "decoder block count does not match the config"
if getattr(tok,"bos_token_id",None) is not None and hasattr(tok,"add_bos_token"): tok.add_bos_token=True   # the lens is fitted with a BOS sink; raw prompts are degraded without one
CONFIG=dict(
    n_max_items=48, raw_min_items=32, band_fixed_frac=(0.38,0.92), band_rule="fixed 38-92% primary; band from data (intermediate top-5 onset to answer top-1 onset at the answer position, >= 6 layers) as a sensitivity arm",
    dose_alphas=(0.5,1.0,1.5,2.0,3.0), control_alphas=(1.0,2.0), unrelated_word="banana", greedy_tokens=4,
    sparse_k=25, ablation_ks=(1,10), exclude_top=10, injection_fracs=(0.01,0.03,0.06,0.12,0.24), sample_n=5, sample_temp=0.7,
    depth_window=8, depth_step=4, wilson_z=1.96, bootstrap_B=2000, seed=0)
torch.manual_seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"]); import random as _random; _random.seed(CONFIG["seed"])
RESULTS={"meta":dict(model=MODEL_ID,lens=LENS_FILE,band=[BAND[0],BAND[-1]],time=time.ctime(),config=dict(CONFIG))}
_T_LAST=[time.time()]
def jsafe(o):
    """the results as strict JSON: NaN and infinity become null (json.dump would write NaN, which strict parsers reject)."""
    if isinstance(o,dict): return {k:jsafe(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [jsafe(v) for v in o]
    if isinstance(o,(float,np.floating)): return float(o) if np.isfinite(o) else None
    return o
def log(key,val):
    RESULTS[key]=val; RESULTS["meta"].setdefault("elapsed_min",{})[key]=round((time.time()-_T_LAST[0])/60,1); _T_LAST[0]=time.time()
    json.dump(jsafe(RESULTS),open("results.json","w"),indent=1,default=float)
@torch.no_grad()
def sample_answers(ids,n=5,temp=0.7,tokens=4,seed=0):
    """n sampled continuations (no KV cache, so hooks apply at every step); for the robustness check of the greedy criterion."""
    outs=[]; gen=torch.Generator(device=dev).manual_seed(seed)
    for _ in range(n):
        cur=ids
        for _ in range(tokens):
            p=torch.softmax(hf(input_ids=cur,use_cache=False).logits[0,-1].float()/temp,-1)
            cur=torch.cat([cur,torch.multinomial(p,1,generator=gen).view(1,1)],1)
        outs.append(tok.decode(cur[0,ids.shape[1]:]))
    return outs

PROMPT_MODE="raw"   # "raw" = plain completion; "chat" = chat template. PIN cell picks the one with more usable items.
def encode(p):
    if PROMPT_MODE=="chat":
        msgs=[{"role":"user","content":p}]
        try:    r=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors="pt",enable_thinking=False)
        except TypeError: r=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors="pt")
        ids=r["input_ids"] if hasattr(r,"keys") else r          # transformers 5 returns a BatchEncoding
        return ids.to(dev)
    return tok(p,return_tensors="pt").input_ids.to(dev)
def sid(s):
    """first-token ids for a concept: bare, space-prefixed, and lowercase variants (paper ignores case formatting).
    A leading whitespace-only token is skipped: tokenizers that split digits encode " 7" as [" ", "7"], and the bare
    space must never stand in for the concept (it would be shared by every number and corrupt every number metric)."""
    out=set()
    for s_ in (s,s.lower()):
        for pre in ("", " "):
            t=tok(pre+s_,add_special_tokens=False).input_ids
            while t and not tok.decode([t[0]]).strip(): t=t[1:]
            if t: out.add(t[0])
    return sorted(out)
def uvec(ids): return W_U[torch.tensor(ids,device=dev)].float().mean(0)
def lensvec(l,ids):  return JMAT[l].float().T@(GAMMA*uvec(ids))          # the direction the lens actually ranks (gain folded in)
def lensvec_paper(l,ids): return JMAT[l].float().T@uvec(ids)             # the paper's stated definition: rows of W_U J, no gain (the paper's Methods, "The Jacobian Lens")
def lens_dir(l,ids): return F.normalize(lensvec(l,ids),dim=0)
def span_positions(ids,span):
    seq=ids[0].tolist()
    for pre in (" ",""):
        sub=tok(pre+span,add_special_tokens=False).input_ids
        for i in range(len(seq)-len(sub)+1):
            if seq[i:i+len(sub)]==sub: return list(range(i,i+len(sub)))
    raise ValueError(f"span not found: {span!r}")
@torch.no_grad()
def logits_last(ids): return hf(input_ids=ids).logits[0,-1].float()
@torch.no_grad()
def logits_all(ids): return hf(input_ids=ids).logits[0].float()
def rank_of(lg,tok_ids): return int(min((lg>lg[i]).sum().item() for i in tok_ids))
@torch.no_grad()
def arank(ids,tok_ids): return rank_of(logits_last(ids),tok_ids)
@torch.no_grad()
def top1(ids): return int(logits_last(ids).argmax())
@torch.no_grad()
def greedy_with_logits(ids,n=4):
    """greedy continuation of n tokens without KV cache (so intervention hooks see the full sequence each step);
    also returns the first step's next-token logits, so a scorer needs no separate forward pass."""
    cur=ids; first=None
    for _ in range(n):
        lg=hf(input_ids=cur,use_cache=False).logits[0,-1]
        if first is None: first=lg.float()
        cur=torch.cat([cur,lg.argmax().view(1,1)],1)
    return tok.decode(cur[0,ids.shape[1]:]),first
def greedy(ids,n=4): return greedy_with_logits(ids,n)[0]
_ARTICLE=re.compile(r"^\W*(the|a|an)\s+",re.I)
def _clean(x): return re.sub(r"[^a-z0-9]","",_ARTICLE.sub("",str(x)).lower())      # a leading article does not count
def _first_word(text):
    m=re.match(r"\s*([A-Za-z0-9]+)",_ARTICLE.sub("",str(text))); return m.group(1).lower() if m else ""
def hit_str(text,name,mode="prefix"):
    """produced-answer match. prefix: cleaned answer starts with the cleaned name (currency, language, country).
    exact: the first alphanumeric word equals the name (numbers, so "6" cannot match "63").
    contains: the cleaned name appears anywhere in the cleaned answer (catches "bulgarian lev").
    word: some alphanumeric word of the answer equals the name (the "contains" analogue for exact names, so "36" does
    not count as containing "3"). Empty names never match."""
    m=_clean(name)
    if not m: return 0
    if mode=="exact": return int(_first_word(text)==m)
    if mode=="contains": return int(m in _clean(text))
    if mode=="word": return int(m in [w.lower() for w in re.findall(r"[A-Za-z0-9]+",str(text))])
    return int(_clean(text).startswith(m))
@torch.no_grad()
def score(ids,target,target_ids,mode="prefix",base_lp=None,true=None,true_ids=None,said=None):
    """one forward + one greedy: produced-answer hit (prefix/exact, and contains), top-1 next-token hit (the paper's
    criterion), log-prob of the target's first token and its shift from base_lp, plus true-answer kept and injected-word said."""
    g,lg=greedy_with_logits(ids); lp=torch.log_softmax(lg,-1)
    if not torch.isfinite(lg).all():                                   # an overflowed forward pass scores as a failure on every criterion
        return dict(hit=0,hit_contains=0,top1=0,lp_t=float("nan"),rank_t=int(lg.numel()),answer="<overflow>",overflow=1,
                    **({"dlp_t":float("nan")} if base_lp is not None else {}),**({"kept":0} if true is not None else {}),
                    **({"rank_true":int(lg.numel())} if true_ids is not None else {}),**({"said":0,"said_contains":0} if said is not None else {}))
    out=dict(overflow=0,hit=hit_str(g,target,mode),hit_contains=hit_str(g,target,"word" if mode=="exact" else "contains"),top1=int(int(lg.argmax()) in target_ids),
             lp_t=float(max(lp[i] for i in target_ids)),rank_t=rank_of(lg,target_ids),answer=g.replace("\n"," ")[:40])
    if base_lp is not None: out["dlp_t"]=out["lp_t"]-base_lp
    if true is not None: out["kept"]=hit_str(g,true,mode)
    if true_ids is not None: out["rank_true"]=rank_of(lg,true_ids)
    if said is not None: out["said"]=hit_str(g,said,"exact"); out["said_contains"]=hit_str(g,said,"contains")   # exact: "Japanese" must not count as saying "Japan"
    return out
ROW_REPORT={}
def rows_csv(name,rows):
    """per-item rows -> rows_<name>.csv, so every reported number can be recomputed from disk. A load report
    (rows written, rows with a non-finite delta ratio, rows with an empty answer) is kept in results.json."""
    ROW_REPORT[name]=dict(n_rows=len(rows),n_overflowed=n_bad(rows),
                          n_empty_answer=sum(1 for r in rows if not str(r.get("answer","x")).strip()))
    RESULTS["meta"]["row_report"]=ROW_REPORT
    if not rows: return
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(f"rows_{name}.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=keys); w.writeheader(); w.writerows(rows)
def content_positions(ids,text):
    """positions to intervene on: the question's own tokens plus the answer position. Position 0 is never
    included: it is the attention-sink token, its residual norm is several times the median (PIN prints the
    ratio), and a norm-matched push there was found to destabilize the forward pass."""
    try: p=span_positions(ids,text)
    except ValueError: p=list(range(1,ids.shape[1]))
    return sorted({q for q in p if q>0}|{ids.shape[1]-1})
@torch.no_grad()
def cache_all(ids,layers):
    with ActivationRecorder(dec,at=layers) as rec:
        model.forward(ids); return {l:rec.activations[l][0].detach() for l in layers}
@torch.no_grad()
def lens_readout(h,l):
    """h [n,d] -> lens logits [n,V] through the verified path: W_U norm(J h)."""
    z=(h.float()@JMAT[l].float().T)
    if _norm is not None: z=_norm(z.to(_norm.weight.dtype))
    return _cap((z.to(W_U.dtype)@W_U.T).float())

_CLEAN={"key":None,"acts":{}}
def clean_cache(ids,layers):
    """clean residuals for ids at layers, memoized on the last prompt seen: the arms of one item reuse one clean forward
    instead of one each. The weights never change during a run, so the cache is exact; a new prompt replaces it."""
    key=tuple(ids[0].tolist())
    if _CLEAN["key"]!=key: _CLEAN["key"]=key; _CLEAN["acts"]={}
    miss=[l for l in layers if l not in _CLEAN["acts"]]
    if miss: _CLEAN["acts"].update(cache_all(ids,miss))
    return {l:_CLEAN["acts"][l] for l in layers}

class Intervene:
    """fns: {layer: fn(h, hc, q) -> delta}, with h the current residual at the sites [n_pos,d] (fp32), hc the clean
    residual at the same layer and sites (from an unhooked forward on ids, memoized per prompt by clean_cache), q the positions. Applies in fp32,
    casts once, logs realized/intended delta norm. Every experiment below uses this one hook. Write arms must be
    clamps (clamp_delta / swap_clamp / push_clamp) so that repeating them across the band does not compound."""
    def __init__(s,fns,posn,ids): s.fns=fns; s.p=posn; s.ids=ids; s.h=[]; s.real=0.0; s.want=0.0
    def __enter__(s):
        pt=torch.tensor(s.p,device=dev); clean=clean_cache(s.ids,list(s.fns)) if s.fns else {}
        for l,fn in s.fns.items():
            def hook(m,i,o,fn=fn,pt=pt,l=l):
                t=o[0] if isinstance(o,tuple) else o; q=pt[pt<min(t.shape[1],clean[l].shape[0])]
                if q.numel()==0: return o
                h=t[0,q,:].float(); d=fn(h,clean[l][q].float(),q)
                t2=t.float().clone(); t2[0,q,:]=h+d; t2=t2.to(t.dtype)
                s.real+=float((t2[0,q,:].float()-t[0,q,:].float()).norm()**2); s.want+=float(d.norm()**2)
                return (t2,)+tuple(o[1:]) if isinstance(o,tuple) else t2
            s.h.append(dec[l].register_forward_hook(hook))
        return s
    def __exit__(s,*a):
        for hh in s.h: hh.remove()
    def ratio(s): return float(np.sqrt(s.real/(s.want+1e-12)))

def swap_delta(h,vs,vt,alpha=1.0):
    """paper's coordinate swap delta: h + V(sigma(c)-c). Returns delta [n,d]. Applied once to a clean residual; inside
    hooks use swap_clamp, which reduces to this at the first layer and holds it at later ones."""
    V=torch.stack([vs,vt],1); Vp=torch.linalg.pinv(V)                       # exact least-squares coordinates
    c=(Vp@h.T).T; return alpha*((c[:,[1,0]]-c)@V.T)
def clamp_delta(h,hc,D,offset):
    """delta that sets h's coordinates in span(D) [d,k] to the clean coordinates plus offset [n,k] (pinv coordinates).
    Idempotent: a second application at the next layer adds nothing unless the model moved those coordinates."""
    Dp=torch.linalg.pinv(D); return ((Dp@hc.T).T+offset-(Dp@h.T).T)@D.T
def swap_clamp(h,hc,vs,vt,alpha=1.0):
    """the paper's clamped coordinate swap: hold the two lens coordinates at the clean ones swapped (alpha scales it)."""
    V=torch.stack([vs,vt],1); c=(torch.linalg.pinv(V)@hc.T).T
    return clamp_delta(h,hc,V,alpha*(c[:,[1,0]]-c))
def delta_clamp(h,hc,V,d):
    """clamp the coordinates in span(V) to clean + d (d computed on the clean residual and lying in span(V))"""
    return clamp_delta(h,hc,V,(torch.linalg.pinv(V)@d.T).T)
def push_clamp(h,hc,v,amount):
    """hold the coordinate along unit(v) at its clean value plus amount ([n,1] or scalar): matched-norm add/remove arms."""
    amount=amount if torch.is_tensor(amount) else torch.full((h.shape[0],1),float(amount),device=h.device)
    return clamp_delta(h,hc,F.normalize(v,dim=0)[:,None],amount)
_ATOM_NORMS={}
@torch.no_grad()
def atom_norms(l,chunk=8192):
    """|v_t| for every vocab token t at layer l, v_t = J^T(gamma*u_t); computed once per layer in row chunks."""
    if l not in _ATOM_NORMS:
        J=JMAT[l].to(torch.bfloat16); g=GAMMA.to(torch.bfloat16); out=[]
        for i in range(0,W_U.shape[0],chunk): out.append(((W_U[i:i+chunk]*g)@J).float().norm(dim=1))
        _ATOM_NORMS[l]=torch.cat(out).clamp_min(1e-6)
    return _ATOM_NORMS[l]
@torch.no_grad()
def nn_omp(x,l,k):
    """nonneg OMP of x [d] against the full J-lens dictionary at layer l. Atom t is v_t = J^T(gamma*u_t); its
    correlation with the residual r is u_t.(gamma*(J r)) / |v_t|, so the [V,d] dictionary is never built.
    returns (J-space component, remainder, selected token ids)."""
    from scipy.optimize import nnls
    J=JMAT[l].float(); r=x.clone(); sel=[]; A=None; coef=None; nrm=atom_norms(l); xc=x.cpu().double().numpy()
    for _ in range(k):
        sc=(W_U@(GAMMA*(J@r)).to(W_U.dtype)).float()/nrm
        if sel: sc[torch.tensor(sel,device=dev)]=-1e9
        t=int(sc.argmax())
        if sc[t]<=0: break
        sel.append(t); a=lensvec(l,[t])[:,None]; A=a if A is None else torch.cat([A,a],1)
        c,_=nnls(A.cpu().double().numpy(),xc); coef=torch.tensor(c,device=dev,dtype=torch.float32)
        r=x-A@coef
    comp=A@coef if A is not None else torch.zeros_like(x)
    return comp,x-comp,sel
def separated(k1,n1,k2,n2):
    """True when arm 1 beats arm 2 by interval separation: Wilson lower bound of arm 1 above the upper bound of arm 2."""
    return wilson(k1,n1)[0]>wilson(k2,n2)[1]
def wilson(k,n,z=1.96):
    if n==0: return (0.0,0.0)
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; hw=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (max(0.0,c-hw),min(1.0,c+hw))
def med(x): return float(np.nanmedian(x)) if len(x) else float("nan")
def n_bad(rows): return sum(1 for r in rows if r.get("overflow",0) or not np.isfinite(r.get("ratio",1.0)))   # overflowed items (scored as failures)

# ---- item pools (single-token first-subtoken answers preferred; PIN screens them) ----
POOL=[("Rome","Italy","Euro","Italian","Europe"),("Paris","France","Euro","French","Europe"),("Berlin","Germany","Euro","German","Europe"),
      ("Madrid","Spain","Euro","Spanish","Europe"),("Lisbon","Portugal","Euro","Portuguese","Europe"),("Athens","Greece","Euro","Greek","Europe"),
      ("Vienna","Austria","Euro","German","Europe"),("Amsterdam","Netherlands","Euro","Dutch","Europe"),("Dublin","Ireland","Euro","English","Europe"),
      ("Helsinki","Finland","Euro","Finnish","Europe"),("Zagreb","Croatia","Euro","Croatian","Europe"),
      ("Tokyo","Japan","Yen","Japanese","Asia"),("Beijing","China","Yuan","Chinese","Asia"),("Seoul","Korea","Won","Korean","Asia"),
      ("Delhi","India","Rupee","Hindi","Asia"),("Islamabad","Pakistan","Rupee","Urdu","Asia"),("Kathmandu","Nepal","Rupee","Nepali","Asia"),
      ("Dhaka","Bangladesh","Taka","Bengali","Asia"),("Bangkok","Thailand","Baht","Thai","Asia"),("Hanoi","Vietnam","Dong","Vietnamese","Asia"),
      ("Jakarta","Indonesia","Rupiah","Indonesian","Asia"),("Manila","Philippines","Peso","Filipino","Asia"),("Tehran","Iran","Rial","Persian","Asia"),
      ("Jerusalem","Israel","Shekel","Hebrew","Asia"),("Ankara","Turkey","Lira","Turkish","Asia"),("Baku","Azerbaijan","Manat","Azerbaijani","Asia"),
      ("Tbilisi","Georgia","Lari","Georgian","Asia"),("Yerevan","Armenia","Dram","Armenian","Asia"),("Astana","Kazakhstan","Tenge","Kazakh","Asia"),
      ("Ulaanbaatar","Mongolia","Tugrik","Mongolian","Asia"),("Vientiane","Laos","Kip","Lao","Asia"),("Kabul","Afghanistan","Afghani","Pashto","Asia"),
      ("Moscow","Russia","Ruble","Russian","Europe"),("Kyiv","Ukraine","Hryvnia","Ukrainian","Europe"),("Warsaw","Poland","Zloty","Polish","Europe"),
      ("Prague","Czechia","Koruna","Czech","Europe"),("Budapest","Hungary","Forint","Hungarian","Europe"),("Sofia","Bulgaria","Lev","Bulgarian","Europe"),
      ("Bucharest","Romania","Leu","Romanian","Europe"),("Belgrade","Serbia","Dinar","Serbian","Europe"),("Tirana","Albania","Lek","Albanian","Europe"),
      ("Stockholm","Sweden","Krona","Swedish","Europe"),("Oslo","Norway","Krone","Norwegian","Europe"),("Copenhagen","Denmark","Krone","Danish","Europe"),
      ("Reykjavik","Iceland","Krona","Icelandic","Europe"),("Bern","Switzerland","Franc","German","Europe"),("London","Britain","Pound","English","Europe"),
      ("Cairo","Egypt","Pound","Arabic","Africa"),("Rabat","Morocco","Dirham","Arabic","Africa"),("Algiers","Algeria","Dinar","Arabic","Africa"),
      ("Tunis","Tunisia","Dinar","Arabic","Africa"),("Nairobi","Kenya","Shilling","Swahili","Africa"),("Kampala","Uganda","Shilling","English","Africa"),
      ("Abuja","Nigeria","Naira","English","Africa"),("Accra","Ghana","Cedi","English","Africa"),("Lusaka","Zambia","Kwacha","English","Africa"),
      ("Luanda","Angola","Kwanza","Portuguese","Africa"),("Maputo","Mozambique","Metical","Portuguese","Africa"),
      ("Ottawa","Canada","Dollar","English","America"),("Canberra","Australia","Dollar","English","Australia"),
      ("Brasilia","Brazil","Real","Portuguese","America"),("Lima","Peru","Sol","Spanish","America"),("Caracas","Venezuela","Bolivar","Spanish","America"),
      ("Havana","Cuba","Peso","Spanish","America"),("Montevideo","Uruguay","Peso","Spanish","America"),("Santiago","Chile","Peso","Spanish","America"),
      ("Bogota","Colombia","Peso","Spanish","America"),("Buenos Aires","Argentina","Peso","Spanish","America"),("Asuncion","Paraguay","Guarani","Spanish","America")]
ELEMENTS=[(1,"Hydrogen","H"),(2,"Helium","He"),(3,"Lithium","Li"),(5,"Boron","B"),(6,"Carbon","C"),(7,"Nitrogen","N"),(8,"Oxygen","O"),
          (9,"Fluorine","F"),(10,"Neon","Ne"),(11,"Sodium","Na"),(12,"Magnesium","Mg"),(13,"Aluminium","Al"),(14,"Silicon","Si"),
          (15,"Phosphorus","P"),(16,"Sulfur","S"),(17,"Chlorine","Cl"),(18,"Argon","Ar"),(19,"Potassium","K"),(20,"Calcium","Ca"),
          (22,"Titanium","Ti"),(24,"Chromium","Cr"),(25,"Manganese","Mn"),(26,"Iron","Fe"),(27,"Cobalt","Co"),(28,"Nickel","Ni"),
          (29,"Copper","Cu"),(30,"Zinc","Zn"),(31,"Gallium","Ga"),(33,"Arsenic","As"),(34,"Selenium","Se"),(35,"Bromine","Br"),
          (36,"Krypton","Kr"),(38,"Strontium","Sr"),(42,"Molybdenum","Mo"),(46,"Palladium","Pd"),(47,"Silver","Ag"),(50,"Tin","Sn"),
          (51,"Antimony","Sb"),(52,"Tellurium","Te"),(53,"Iodine","I"),(54,"Xenon","Xe"),(56,"Barium","Ba"),(74,"Tungsten","W"),
          (77,"Iridium","Ir"),(78,"Platinum","Pt"),(79,"Gold","Au"),(80,"Mercury","Hg"),(82,"Lead","Pb"),(83,"Bismuth","Bi"),(92,"Uranium","U")]
TEMPLATES={"symbol":["Q: In one word, what is the chemical symbol of the element with atomic number {n}?\nA:",
                     "The chemical symbol of the element with atomic number {n} is"],
           "alias":["{ctx} is the",
                    "{ctx} is"],
           "arith":["Q: In one number, what is {expr}?\nA:",
                    "{expr} ="],
           "currency":["The currency used in the country whose capital is {cap} is the",
                       "The currency of the country whose capital is {cap} is the",
                       "In the country whose capital is {cap}, prices are quoted in the",
                       "Q: What is the currency of the country whose capital is {cap}?\nA: The",
                       "Q: In one word, what is the currency of the country whose capital is {cap}?\nA:",
                       "Fact: The currency used in the country whose capital is {cap} is"],
           }   # language and continent questions are derived from the chosen currency template by prop_template
def prop_template(prop):
    """language / continent question in the same style as the chosen currency template (string substitution)."""
    import re as _re
    tpl=TEMPLATES["currency"][TPL_IDX]
    rep={"language":"the main language spoken in","continent":"the continent of"}[prop]
    return _re.sub(r"[Tt]he currency (used in|of)",lambda m: rep[:1].upper()+rep[1:] if m.group(0)[0]=="T" else rep,tpl)   # keep the capital at a sentence start
# Four task families share E3. Each item: cue (what the prompt names), intermediate (never named as the thing asked about),
# answer, plus an alt intermediate and its answer. match mode: prefix for words, exact for numbers.
TASKS={"currency":"prefix","language":"prefix","alias":"prefix","arith":"exact"}
# In-context alias binding: two nonsense names are bound to two countries in the prompt and the question asks for the
# currency of one of them, so the country has to be resolved in context before its currency is retrieved (no memorized
# cue-to-answer shortcut). The other name is bound to a third country, the swap target is checked to be absent from the
# prompt, the queried binding alternates between first and second, and the intervention sites are the question's own
# tokens and the answer position, never the bindings (an edit there would rewrite the context, not the intermediate).
ALIAS_NAMES=["glorb","snarp","vintle","quorz","drabik","fenwop","mirtle","zandor","plosk","grevin","tumblo","braxil","yindle","corvash","nupty","skelb"]
def alias_pool():
    import random as _r
    out=[]
    for i,(cap,ctry,curr,lang,cont) in enumerate(POOL):
        g=_r.Random(1000+i); a,b=g.sample(ALIAS_NAMES,2); dist=g.choice([p[1] for p in POOL if p[1]!=ctry])
        defs=f"Let {a} = {ctry} and {b} = {dist}." if i%2==0 else f"Let {b} = {dist} and {a} = {ctry}."
        q=f"The currency of {a}"; out.append(dict(cue=f"{defs} {q}",query=q,inter=ctry,ans=curr,cap=cap,ctry=ctry,curr=curr,lang=lang,cont=cont,distractor=dist))
    return out
def item_sites(it,ids,text):
    """intervention sites for an item: the question's own tokens plus the answer position; for alias items, only the
    query ("The currency of <name>") and the answer position, never the bindings."""
    if it.get("query"): return sorted(set(span_positions(ids,it["query"]))|{ids.shape[1]-1})
    return content_positions(ids,text)
# Two-step arithmetic: (a - b) * c, with the intermediate d = a - b a single digit (2-9) that appears nowhere in the prompt,
# so it is one token in both tokenizers (Qwen and Gemma split numbers into digits, so a two-digit intermediate would be
# two tokens). Not a memorized fact: the answer has to be computed through d. One item per (d, c).
ARITH=[]
for _d in range(2,10):
    for _c in range(3,10):
        for _a in [11+((_d*7+_c*3+_k)%9) for _k in range(9)]:     # rotate the start so the subtractions vary across items
            _b=_a-_d
            if _b>=2 and str(_d) not in f"{_a}{_b}{_c}": ARITH.append((f"({_a} - {_b}) * {_c}",str(_d),str(_d*_c),_c)); break
ITEMS_BY_TASK={}; CAPP_BY_TASK={}
ITEMS=[]   # filled by PIN (the currency task, for backwards-compatible cells): dicts with cap,ctry,curr,lang,cont and the alt target's actry,acurr,alang,acont
CAPP=None  # filled by PIN: chosen currency template (callable); TPL_IDX = its index in TEMPLATES['currency']
TPL_IDX=0
print(f"primitives | NL={NL} DM={DM} BAND={BAND[0]}-{BAND[-1]} ({len(BAND)}) | gamma min/med/max {GAMMA.min():.2f}/{GAMMA.median():.2f}/{GAMMA.max():.2f}")

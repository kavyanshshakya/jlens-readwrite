# 2b. Tests
# Seventeen checks of the primitives above, using about a dozen short forward passes. They gate the run: determinism,
# concept token ids (never a bare space), position finding, rank and interval helpers (with leading articles), hook identity on zero delta and clean removal
# on exit, realized delta through the bf16 cast, swap algebra, the clamp convention (first application equals the
# paper's swap, idempotence, equal displacement of swap, add and random arms on a multi-layer toy stream, and on the
# model: swapped clean coordinates held at every band layer), an overflowed forward scored as a failure, agreement of
# lens_readout with jlens.apply, lens-vector self-consistency, recovery of a planted sparse combination, the
# final-norm gain (and that it matches the norm layer's output), and the logit-softcapping and BOS conventions of the official wrapper.
import numpy as np, torch, torch.nn.functional as F
_T=[]
def test(name):
    def deco(fn): _T.append((name,fn)); return fn
    return deco
_ids=encode("The capital of France is"); _T0=_ids.shape[1]

@test("sid never returns a whitespace-only token, for words and for digits")
def _():
    for w in ("Euro","Italy","Fe","7","42"):
        ids=sid(w); assert ids and all(tok.decode([i]).strip() for i in ids), f"{w!r} -> {[tok.decode([i]) for i in ids]}"
    assert all(tok.decode([i]).strip().startswith("7") for i in sid("7"))

@test("forward is deterministic (no dropout / sampling in the path)")
def _():
    a=logits_last(_ids); b=logits_last(_ids); assert torch.equal(a,b)

@test("span_positions finds a span inside templated ids and decodes to it; missing span raises")
def _():
    p=span_positions(_ids,"capital of France"); assert "capital of France" in tok.decode(_ids[0,p])
    try: span_positions(_ids,"zzqx not here"); raise AssertionError("did not raise")
    except ValueError: pass

@test("rank_of: argmax token has rank 0; wilson matches known values")
def _():
    lg=logits_last(_ids); assert rank_of(lg,[int(lg.argmax())])==0
    lo,hi=wilson(4,8); assert abs(lo-0.215)<0.01 and abs(hi-0.785)<0.01
    assert hit_str("Euro<|im_end|>","Euro")==1 and hit_str("Eurozone","Euro")==1 and hit_str("5\n","5")==1 and hit_str("7","5")==0 and hit_str("anything","")==0
    assert hit_str("Fe<|im_end|>","F","exact")==0 and hit_str("F<|im_end|>","F","exact")==1 and hit_str(" Fe","Fe","exact")==1
    assert hit_str("bulgarian lev","lev","contains")==1 and hit_str("bulgarian lev","lev","prefix")==0
    assert hit_str(" The euro.","Euro")==1 and hit_str("a Yen","Yen")==1 and hit_str("The Fe","Fe","exact")==1 and hit_str("Theodore","The")==1
    assert hit_str("","Euro")==0 and hit_str("<overflow>","Euro")==0
    assert hit_str("Carbon","C","word")==0 and hit_str("it is C.","C","word")==1 and hit_str("Fe","F","word")==0

@test("Intervene: zero delta leaves logits bit-identical; hooks are removed on exit")
def _():
    clean=logits_last(_ids)
    with Intervene({l:(lambda h,hc,q: torch.zeros_like(h)) for l in BAND[:3]},list(range(_T0)),_ids): z=logits_last(_ids)
    assert torch.equal(clean,z), "zero delta changed logits (dtype round-trip is not identity)"
    assert len(hf._forward_hooks)==0 and all(len(dec[l]._forward_hooks)==0 for l in BAND), "hooks leaked"
    assert torch.equal(clean,logits_last(_ids))

@test("Intervene: realized/intended ratio ~1 for a known delta (bf16 cast is not eating it)")
def _():
    c=cache_all(_ids,[BAND[0]]); h=c[BAND[0]][-1].float(); d=F.normalize(torch.randn(DM,device=dev),dim=0)*0.05*h.norm()
    with Intervene({BAND[0]:(lambda hh,hc,q: d[None,:].expand(hh.shape[0],-1))},[_T0-1],_ids) as hk: logits_last(_ids)
    assert 0.9<hk.ratio()<1.1, f"ratio {hk.ratio():.3f}"

@test("swap_delta: coordinates are permuted, complement untouched, linear in alpha, zero for identical vectors")
def _():
    torch.manual_seed(0); h=torch.randn(3,DM,device=dev)*10; vs=torch.randn(DM,device=dev); vt=torch.randn(DM,device=dev)
    V=torch.stack([vs,vt],1); Vp=torch.linalg.pinv(V)
    d=swap_delta(h,vs,vt,1.0); c0=(Vp@h.T).T; c1=(Vp@(h+d).T).T
    assert torch.allclose(c1,c0[:,[1,0]],atol=1e-2,rtol=1e-2), "coordinates not swapped"
    P=V@Vp; assert torch.allclose(d-(P@d.T).T,torch.zeros_like(d),atol=1e-2), "delta leaves span(V)"
    assert torch.allclose(swap_delta(h,vs,vt,2.0),2*d,atol=1e-3)
    assert swap_delta(h,vs,vs.clone(),1.0).abs().max()<1e-2

@test("clamps on one site: first application equals the paper's swap, idempotent, add/remove/random arms have the swap's norm")
def _():
    torch.manual_seed(1); hc=torch.randn(4,DM,device=dev)*10; vs=torch.randn(DM,device=dev); vt=torch.randn(DM,device=dev)
    d1=swap_clamp(hc,hc,vs,vt); assert torch.allclose(d1,swap_delta(hc,vs,vt),atol=1e-2,rtol=1e-3), "first application differs from swap_delta"
    assert swap_clamp(hc+d1,hc,vs,vt).abs().max()<1e-2, "swap clamp is not idempotent"
    N=swap_delta(hc,vs,vt).norm(dim=-1,keepdim=True)
    for v,a in ((vs,-N),(vt,N),(torch.randn(DM,device=dev),N)):
        d=push_clamp(hc,hc,v,a); assert torch.allclose(d.norm(dim=-1,keepdim=True),N,rtol=1e-3), "arm norm differs from the swap's"
        assert push_clamp(hc+d,hc,v,a).abs().max()<1e-2, "push clamp is not idempotent"

@test("clamps across layers (toy stream): swap ends swapped, swap/add/random displacements all equal N at the last layer")
def _():
    g=torch.Generator(device=dev).manual_seed(2); L=len(BAND); vs=torch.randn(DM,device=dev,generator=g); vt=torch.randn(DM,device=dev,generator=g)
    r=torch.randn(DM,device=dev,generator=g); h0=torch.randn(1,DM,device=dev,generator=g)*10
    noise=[torch.randn(1,DM,device=dev,generator=g)*0.1 for _ in range(L)]; clean=[h0]
    for l in range(L-1): clean.append(clean[-1]+noise[l])
    Vp=torch.linalg.pinv(torch.stack([vs,vt],1)); N=lambda hc: swap_delta(hc,vs,vt).norm(dim=-1,keepdim=True)
    def run(fn):
        h=h0.clone()
        for l in range(L):
            if l>0: h=h+noise[l-1]
            h=h+fn(h,clean[l])
        return h
    hs=run(lambda h,hc: swap_clamp(h,hc,vs,vt)); c=(Vp@clean[-1].T).T
    assert torch.allclose((Vp@hs.T).T,c[:,[1,0]],atol=1e-2,rtol=1e-3), "swap does not hold the swapped clean coordinates"
    n=float(N(clean[-1]))
    for fn in (lambda h,hc: swap_clamp(h,hc,vs,vt),lambda h,hc: push_clamp(h,hc,vt,N(hc)),lambda h,hc: push_clamp(h,hc,r,N(hc)),lambda h,hc: push_clamp(h,hc,vs,-N(hc))):
        dd=float((run(fn)-clean[-1]).norm()); assert abs(dd-n)<1e-2*n+1e-3, f"displacement {dd:.3f} vs N {n:.3f}"

@test("clamps on the model: the swap holds the swapped clean coordinates and a push holds clean+N at every band layer")
def _():
    lay=BAND[:4]; vs={l:lensvec(l,sid("Italy")) for l in lay}; vt={l:lensvec(l,sid("Japan")) for l in lay}; posn=[_T0-1]
    c=cache_all(_ids,lay); seen={}
    def grab(l):
        def hk(m,i,o): seen[l]=(o[0] if isinstance(o,tuple) else o)[0,posn].float()
        return hk
    for fns,check in (({l:(lambda h,hc,q,l=l: swap_clamp(h,hc,vs[l],vt[l])) for l in lay},"swap"),
                      ({l:(lambda h,hc,q,l=l: push_clamp(h,hc,vt[l],swap_delta(hc,vs[l],vt[l]).norm(dim=-1,keepdim=True))) for l in lay},"push")):
        with Intervene(fns,posn,_ids):
            hs=[dec[l].register_forward_hook(grab(l)) for l in lay]
            try: logits_last(_ids)
            finally:
                for x in hs: x.remove()
        for l in lay:
            hc=c[l][posn].float(); h=seen[l]
            if check=="swap":
                V=torch.stack([vs[l],vt[l]],1); Vp=torch.linalg.pinv(V); cc=(Vp@hc.T).T; ch=(Vp@h.T).T
                err=float(((ch-cc[:,[1,0]])@V.T).norm()/(swap_delta(hc,vs[l],vt[l]).norm()+1e-6))
                assert err<0.1, f"layer {l}: span(V) part off by {err:.3f} of the swap norm"
            else:
                u=F.normalize(vt[l],dim=0); N=float(swap_delta(hc,vs[l],vt[l]).norm()); got=float((h-hc)@u)
                assert abs(got-N)<0.05*N, f"layer {l}: push holds {got:.2f}, want {N:.2f}"

@test("an overflowed forward pass is scored as a failure on every criterion and counted")
def _():
    with Intervene({BAND[0]:(lambda h,hc,q: torch.full_like(h,float("inf")))},[_T0-1],_ids): sc=score(_ids,"Paris",sid("Paris"),"prefix",0.0,"Paris",sid("Paris"),"Paris")
    assert sc["overflow"]==1 and sc["hit"]==0 and sc["top1"]==0 and sc["kept"]==0 and sc["said"]==0, sc
    assert n_bad([dict(sc,ratio=1.0)])==1

@test("logit softcapping and BOS follow the official wrapper")
def _():
    assert SOFTCAP is None or float(lens_readout(cache_all(_ids,[BAND[0]])[BAND[0]][-1:],BAND[0]).abs().max())<=SOFTCAP+1e-3
    if getattr(tok,"bos_token_id",None) is not None and hasattr(tok,"add_bos_token"): assert tok.add_bos_token is True

@test("lens_readout matches the official jlens.apply (logit-vector corr > 0.99 at a mid layer)")
def _():
    lmid=BAND[len(BAND)//2]; ll,_,_=lens.apply(model,"The capital of France is",positions=[-1])
    ids=model.encode("The capital of France is"); h=cache_all(ids,[lmid])[lmid][-1:]
    ours=lens_readout(h,lmid)[0]; theirs=(ll[lmid][0] if ll[lmid].dim()==2 else ll[lmid]).float().to(dev)
    r=float(torch.corrcoef(torch.stack([ours,theirs]))[0,1]); assert r>0.99, f"corr {r:.4f}"

@test("lens vector is the direction that raises its own token's lens logit and rank")
def _():
    lmid=BAND[len(BAND)//2]; h=cache_all(_ids,[lmid])[lmid][-1:].float()
    for w in ("Italy","Yen"):
        ids=sid(w); d=lens_dir(lmid,ids); h2=h+0.2*h.norm()*d[None,:]
        l0,l1=lens_readout(h,lmid)[0],lens_readout(h2,lmid)[0]
        g0=max(float(l0[i]) for i in ids); g1=max(float(l1[i]) for i in ids)
        assert g1>g0 and rank_of(l1,ids)<rank_of(l0,ids), f"{w}: logit {g0:.2f}->{g1:.2f}, rank {rank_of(l0,ids)}->{rank_of(l1,ids)}"

@test("nn_omp recovers a planted 2-atom nonnegative combination")
def _():
    lmid=BAND[len(BAND)//2]; A,B=sid("Italy"),sid("Yen")
    x=2.0*lensvec(lmid,[A[0]])+1.0*lensvec(lmid,[B[0]]); comp,rem,sel=nn_omp(x,lmid,6)
    assert any(s in A for s in sel) and any(s in B for s in sel), f"selected {[tok.decode([s]) for s in sel]}"
    assert rem.norm()/x.norm()<0.15, f"residual {float(rem.norm()/x.norm()):.3f}"

@test("GAMMA was found and is not trivially uniform; W_U shape matches")
def _():
    assert W_U.shape[1]==DM and GAMMA.numel()==DM and float(GAMMA.std())>1e-3

@test("GAMMA is the final norm's actual gain: _norm(x) = GAMMA * x / rms(x) (catches weight vs 1+weight)")
def _():
    x=torch.randn(8,DM,device=dev)*3; eps=float(getattr(_norm,"variance_epsilon",getattr(_norm,"eps",1e-6)))
    ref=GAMMA[None,:]*x/torch.sqrt(x.pow(2).mean(-1,keepdim=True)+eps); got=_norm(x.to(_norm.weight.dtype)).float()
    r=float(torch.corrcoef(torch.stack([got.flatten(),ref.flatten()]))[0,1]); sc=float((got.norm()/ref.norm()))
    assert r>0.999 and abs(sc-1)<0.02, f"corr {r:.5f}, scale {sc:.4f}: GAMMA does not match the norm layer"

fails=0
for name,fn in _T:
    try: fn(); print(f"PASS  {name}")
    except Exception as e: fails+=1; print(f"FAIL  {name}: {type(e).__name__}: {e}")
print(f"\n{len(_T)-fails}/{len(_T)} tests passed"); log("tests",dict(passed=len(_T)-fails,total=len(_T)))
assert fails==0, "fix the failing primitives before running experiments"

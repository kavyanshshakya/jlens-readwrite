# 2a. Analysis plan and provenance
# Written before any experiment runs. The rules below are what the summary cell reads the results against, and their
# hash is recorded in results.json so a reader can check nothing moved after the numbers came in. The file holds no
# timestamp, so the same plan always gives the same hash; the time it was fixed is established outside it, by
# committing ANALYSIS_PLAN.json to the public repository before the run and quoting that commit. The disclosure field
# says what came before the plan.
import hashlib, json, subprocess, sys, platform, torch, transformers, time
from huggingface_hub import hf_hub_download
PLAN={
 "model": MODEL_ID, "lens": LENS_FILE,
 "scoring": "each trial scored three ways on one forward pass: produced answer (four greedy tokens; prefix match for words, "
            "exact first-word match for numbers; a contains match reported alongside), top-1 next token, log-prob "
            "shift of the target's first token. Wilson 95% intervals. Overflowed items counted, never dropped.",
 "band": "primary: the paper's fixed 38-92% band; the workspace band measured in PIN (g) (intermediate onset to answer onset at the answer position, on the currency items) is a sensitivity arm in E3", "sites": "question tokens plus the answer position; position 0 excluded; the paper's every-position protocol where stated",
 "tasks": list(TASKS.keys()), "dose": list(CONFIG["dose_alphas"]), "config": dict(CONFIG),
 "validity": "a table is void if its median realized/intended delta ratio is outside [0.9,1.1]",
 "primary decision rule": "an arm beats its control when its Wilson 95% lower bound exceeds the control's upper bound (interval separation); "
                          "the ratio and percentage rules below are effect-size guidance and are ours, not from the literature. Comparators from "
                          "the paper: multi-hop 54-70% (3.3), verbal report 88% top-5 (3.1), J-component 61% / raw 60% / remainder 28% (3.3), "
                          "onset 17 points earlier (3.3), top-10 exclusion and k=10 ablation (3.5.2), k=25 sparse split (3.3).",
 "C1 swap installs (E3, E4)": {"supported": "any criterion puts the swap at alpha 1 (band-wide, single-layer or 5-layer window, each against its own random arm) at least 2x the random arm and at least 25% of trials on any set",
                               "not supported": "every criterion puts the swap within 1.5x of the random arm on every set"},
 "C2 verbalization (E3, E3b)": {"supported": "add-target: intermediate said >= 3x target answered and >= 25% of items, in at least two tasks",
                                "not supported": "target answered >= intermediate said in any task"},
 "C3 answer component (E10)": {"supported": "component alone >= 3x the vector minus component", "not supported": "vector minus component >= component alone"},
 "C4 frame vs vector (E6)": {"supported": "top-10 removes the answer >= 3x the norm-matched random subspace and >= 3x the norm-matched unrelated J-space top-10 (each pooled over three seeds), and one vector removes <= half of what top-10 removes; read only where the top-10 arm's median KL from clean is within 2x of the norm-matched unrelated J-space arm's, otherwise reported as severity-confounded; the natural-norm unrelated arm is reported beside it"},
 "C5 monitor (E12)": {"supported": "at the peak layer fixed in PIN, lens top-1 >= 2x probe and logit lens on the two-step present prompts with the lens's country-bootstrap lower bound above both baselines' point estimates, and false attribution on distractors <= 25%",
                      "weak": "lens top-1 >= 2x baselines but false attribution > 50%"},
 "E1 verbal report (paper 3.1)": {"reproduces": "swap x1 puts the target in the top-5 on >= 50% of trials and produced >= 25%, with random @N <= 10%",
                                   "fails": "swap x1 top-5 <= 20%"},
 "E2 introspection (paper Fig. 7)": {"reportable not blurted": "at some fraction, reported >= 40% while blurted <= 10% at the same fraction",
                                      "blurts": "blurted >= reported at every fraction"},
 "E9 learned write": {"budget suffices upstream": "learned @ question tokens produces the target on >= 50% while random @ budget <= 10%",
                       "budget does not suffice": "learned @ question tokens <= 25%",
                       "reads as the intermediate": "cos(learned, target country lens direction) >= 0.3 and the lens top-3 of the learned vector names the country on most items",
                       "prompt-specific": "transfer to the rephrased prompt <= half the in-prompt rate"},
 "E15 monitorability under instruction": {"robust": "identified-at-answer-position under 'suppress' >= 0.75x 'none' while the answer stays correct on >= 75%",
                                         "evadable": "identified under 'suppress' <= 0.5x 'none' while the answer stays correct on >= 75%"},
 "E16 persistence": {"persists": "identified at turn two on >= 50% of injected concepts (turn-one activations kept) and <= 10% of controls",
                     "decays": "identified at turn two within 10 points of the control rate"},
 "E3 depth of the write": {"band clamp is the obstacle": "the single-layer swap x1 or either 5-layer-window swap x1 (at the peak layer, and at the second readability peak at least 8 layers away) beats its random arm by interval separation while the band-wide swap x1 does not",
                           "depth is not the obstacle": "neither the single-layer nor either window swap beats its random arm"},
 "E3 one-hop control": {"write steers the lookup": "one-hop swap x1 beats its random arm by interval separation",
                        "the hidden intermediate is the obstacle": "one-hop swap x1 beats its random arm while the two-hop swap x1 does not",
                        "the write cannot steer the lookup either": "one-hop swap x1 does not beat its random arm"},
 "E3 format check (language, raw vs chat)": {"format is not the obstacle": "raw-format and chat-format swap x1 (produced) are not interval-separated, with the same verdict against their own random arms",
                                              "format matters": "raw-format and chat-format swap x1 (produced) are interval-separated; each task's claims are then stated for its own prompt format only"},
 "E6 one-step selectivity": {"selective for multi-step": "top-10 J-space ablation keeps the one-step answer interval-separated above the two-hop currency answer",
                              "breaks output generally": "one-step kept within 1.5x of two-hop kept under top-10 ablation"},
 "E5b J++": {"readable": "read only if the J++ readout check at the peak layer is within 10 points of the primary lens or above it",
             "J++ writes": "J++ swap x1 beats its random arm by interval separation",
             "J++ writes better than the J-lens": "J++ swap x1 interval-separated above E3 currency swap x1 (same items and sites)"},
 "E7/E8": {"lens is the write direction": "adding the target's own lens direction answers the target >= the per-prompt gradient at equal norm"},
 "E11": {"paper control holds": "intermediate-swap onset >= 10 points shallower than answer-swap onset with a positive peak"},
 "E13": {"replicates": "J-component >= 0.75x full probe and remainder <= 0.5x J-component at the alpha where full probe >= 25%",
        "uninformative": "full probe < 25% at both alphas"},
 "loading": {"paper account": "swap successes at least 3:1 in the above-median-loading half"},
 **({"check stage (Gemma)": "Before this plan was fixed, the Gemma check stage was run without experiments. Its first write-geometry "
        "diagnostic, (h), measured the swap against the raw residual (0.02-0.06% at layers 31 and 50) and was to be read against "
        "a gate calibrated on Qwen; an outside review traced the small size to a few large, near-constant residual channels. "
        "PIN (h2) was added: against the residual centred over prompts the swap is 14% (L23), 1.1% (L31) and 0.6% (L50), and "
        "on 'The capital of France is' a band-wide France->Japan swap moves ' Tokyo' from rank 68 to 0 (realized/intended "
        "1.000; random at the same norm: rank 38). The gain-folded lens vector stays the write direction, as on Qwen. No "
        "experiment from cell 4 onward was run on Gemma before this plan."} if MODEL=="gemma" else {}),
 "disclosure": "A pilot of an earlier design of this study was run on Qwen3.6-27B before this plan was written; it shaped "
               "the choice of controls. Earlier versions of this plan were revised after outside design reviews, with only the "
               "pipeline checks and the E1 positive control seen. No pilot "
               "data and no results from those runs are used or reported here. Every threshold above was written before this run.",
}
open("ANALYSIS_PLAN.json","w").write(json.dumps(PLAN,indent=1,sort_keys=True))
plan_hash=hashlib.sha256(open("ANALYSIS_PLAN.json","rb").read()).hexdigest()[:16]
lens_path=hf_hub_download(LENS_REPO,filename=LENS_FILE); lens_hash=hashlib.sha256(open(lens_path,"rb").read(1<<26)).hexdigest()[:16]
prov=dict(plan_sha256_16=plan_hash,lens_file=LENS_FILE,lens_sha256_16_head=lens_hash,model=MODEL_ID,model_revision=getattr(hf.config,"_commit_hash",None),
          lens_n_prompts=int(getattr(lens,"n_prompts",0) or 0),torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),
          gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,quant=("nf4 double-quant, bf16 compute" if QUANT_4BIT else "full bf16 weights"),seed=CONFIG["seed"],
          chat_template_sha256_16=hashlib.sha256((tok.chat_template or "").encode()).hexdigest()[:16],vocab_size=int(W_U.shape[0]))
RESULTS["provenance"]=prov; log("plan",PLAN)
RESULTS["meta"]["plan_written_local_time"]=time.ctime()          # informational only; not part of the hashed file
print(json.dumps(prov,indent=1)); print(f"\nANALYSIS_PLAN.json written, sha256[:16]={plan_hash}")
print("commit ANALYSIS_PLAN.json publicly before running the experiments (cell 4 onward)")

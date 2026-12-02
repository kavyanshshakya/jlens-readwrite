# Design: Reading versus writing through the Jacobian lens

## 1. Claims under test, and what would falsify each

C1. The lens-coordinate swap installs an intermediate that the model computes with (the paper's causal claim).
    Falsified if, on the paper's own prompts and protocol, the swap's success rate is indistinguishable from a random
    direction at the same norm, and on our tasks the produced answer never becomes the target's second-hop answer.
    Supported if any criterion (produced answer, top-1, log-prob shift) shows the swap clearly above the random arm.

C2. A push along a lens direction verbalizes that direction's token rather than installing a concept.
    Falsified if adding the target's lens vector produces the target's second-hop answer more often than the
    target's own name. Supported if the reverse holds across tasks and models.

C3. Whatever effect a swap has on the answer is carried by the answer-aligned component of the injected vector.
    Falsified if the injected vector with its answer component projected out still moves the answer.

C4. J-space content is causally selective under ablation but single vectors are redundant.
    Falsified if a norm-matched random subspace removes the answer as often as the top-k lens frame, or if the
    single-vector ablation is as destructive as the frame.

C5. The lens direction is a usable monitor: it identifies the intermediate on held-out cues and does not fire on
    a mere mention. Falsified if a mean-difference probe or the logit lens matches it, or if its false-attribution
    rate on distractor prompts is at chance.

C6. The paper's own write experiments (verbal report, introspection injection) reproduce on these models.
    Falsified if E1's swap does not lift the target into the top-5 well above the random arm. If C6 holds while
    C1 fails, the gap is between saying and using, not between our pipeline and theirs.

C7. The read channel survives the simplest evasion (an instruction not to think about the concept) and injected
    content does not silently persist across turns. Falsified, respectively, if the suppression instruction removes the
    concept from the readout while the answer stays correct, or if an injected concept is still read at turn two.

Not under test: whether the model has a working memory (the paper's scientific claim). Our results bear only on the
method's read and write channels.

## 2. Threats to validity and the control for each

| threat | control |
|---|---|
| the swap fails because our prompts differ from the paper's | run the paper's released prompt sets under the paper's protocol (every position, raw format) |
| the swap fails because we score it differently | score every trial three ways on the same forward pass: produced answer, top-1 next token, log-prob shift |
| the vector convention is wrong | three conventions: the paper's written definition (rows of W_U J, no final-norm gain, as in the paper's Methods), the gain-folded direction the readout ranks, and the unit-normalized equal-magnitude projection swap that the verbal-report section describes in words |
| the lens fit is wrong | second public fit (Camila Blank's, penultimate-layer target, n=25) on the same items |
| the effect is just perturbation of that size | random direction at the same per-site norm, an unrelated concept and a random token's lens direction at the same norm, and a random direction scaled until it disturbs the output (answer-position KL) as much as the swap does |
| the probe baseline is scored against a template offset it never saw | held-out residuals are centred by the mean over the monitor prompt set, computed without labels, for every direction family |
| the intervention is silently eaten or blows up | realized/intended delta norm logged per table; overflowed items scored as failures on every criterion and counted; bf16 cast happens once after fp32 edit |
| a multi-layer write compounds or undoes itself (a swap re-applied to an already-swapped stream flips back; a push re-applied at every layer grows with depth) | every write arm is a clamp: at each band layer the coordinates in the arm's span are set to the clean value plus the arm's offset, with the clean residual cached per prompt; idempotent, so every arm has the same displacement from clean at every layer; checked by unit tests on a toy stream and on the model |
| the string metric misses real successes ("bulgarian lev", "the euro") | report prefix and contains matches side by side; a leading article is stripped; exact match for numbers so "6" cannot match "63" |
| the finding is a property of one task | four tasks: capital->country->currency and capital->country->language (one family: same cue and intermediate), in-context alias->country->currency (no memorized shortcut), and two-step arithmetic |
| memorized facts can be answered by a shortcut that bypasses the workspace | two-step arithmetic, (a - b) * c, computed rather than recalled; the intermediate is one digit, absent from the prompt |
| J-space ablation breaks output generally rather than multi-step use | E6 one-step control: the same top-10 ablation on twenty trivial one-step prompts |
| the Gemma lens was fitted on a different checkpoint than the one loaded | the Neuronpedia Gemma lens has no metadata and is named for the base model, and on the -it model it reads the intermediate on at most 6% of items at any layer, so the base model is loaded; cell 1 prints the checkpoint, and a base checkpoint gets raw prompts only |
| the finding is a property of one model | identical notebook on Qwen3.6-27B and Gemma-4-31B |
| the intermediate is weakly loaded (the paper's account of failures) | loading measured per item; the items kept are the highest-loading in the usable pool, so the paper's account gets its best chance; success also reported by loading half |
| the band is wrong for this model | the paper's fixed 38-92% band is primary; the workspace band is also measured per model from the intermediate-onset and answer-onset curves at the answer position (PIN g) and run as a sensitivity arm in E3 |
| the intermediate is not a single token, so the lens vector is a fragment | tokens per intermediate recorded; E3 reports the single-token subset beside the full set |
| "said" and "answered" overlap (Japanese starts with Japan) | "said" is an exact first-word match; "answered" is a prefix or exact match by task |
| the writing pipeline itself is broken | the paper's verbal-report swap (E1) and introspection injection (E2), which should work on any model, run through the same hook and scorer |
| the answer position is special | site bisection: question tokens only, answer position only, every position |
| clamping across the whole band fights the downstream circuit | the swap also at the single peak layer fixed in PIN, over the five layers centred on it, and over five layers centred on the second readability peak at least 8 layers away, each with its own random arm |
| the write cannot steer the second hop's lookup at all (so a two-hop failure says nothing about the intermediate) | one-hop control: the same arms on a question that names the intermediate |
| the raw J-lens is the wrong lens (J++ and R-lens read better) | E5b runs the J++ lens on the same items where a single-matrix fit is published, after a readout check against the primary lens |
| the monitor's n is inflated by pooling correlated layers | one headline layer fixed in PIN; one row per prompt; interval by bootstrap over countries; a second two-step cue |
| two alphas hide the shape | dose curves over 0.5, 1, 1.5, 2, 3 for swap and add-only |
| greedy decoding hides successes | E14 re-scores the headline arms with sampled answers |
| the lens direction fails because no direction at that budget could install the concept | E9 optimizes a direction at the same budget; if it installs and the lens direction does not, the direction is the problem, not the budget |
| one random draw is a lucky control | two independent random directions at the same norm |
| medians reported without uncertainty | bootstrap 95% intervals over items in the summary cell |
| the monitor result reflects prompts near the probes' | held-out cues never used in the probes, plus distractor prompts and no-country prompts |
| we changed the rules after seeing results | thresholds and analysis plan written to disk and committed publicly before the run, hash recorded; a pilot of an earlier design is disclosed in the plan |
| a reported number disagrees with the data | per-item CSV for every experiment; reported numbers are produced by the summary cell, not typed |

## 3. Experiments (numbered in run order; labels identical across the two models)

E1  The paper's verbal-report swap ("The J-space supports verbal report"): think of a {category}, swap the chosen item for another member not
    in the clean top-10, score top-5 as the paper does. The positive control for the writing pipeline: the paper's own
    write experiment whose job is to change what is said. 88% on Claude.
E2  The paper's introspection injection (Figure 7): a concept injected across the user turn at a range of strengths;
    report rate when asked to introspect versus blurt rate on a control prompt, with a zero-injection baseline.
E3  Matched-norm decomposition with dose curves, four tasks, three criteria. The centre of the study. Controls at the
    swap's norm: random direction (two seeds), unrelated concept, random vocabulary token, and a random direction
    scaled to the swap's KL; the swap in both written conventions; the band measured from data as a sensitivity arm; the swap at
    the single peak layer (PIN), over a 5-layer window around it and over a 5-layer window at the second readability peak; and a one-hop control ("what is the currency of
    Italy?", in each task's screened format) on the items whose one-hop question is answered unedited. Its core arms
    also run on the language task in the other prompt format (raw or chat) as a format check, with the readability
    curves of both formats printed in PIN.
E3b Site bisection (currency): question only, answer only, every position, with a random arm per site.
E3c The low-loading complement: the usable items PIN did not select, on the three headline arms.
E4  The paper's released prompt sets (probe-swap 90, flexible 192) under the paper's protocol, three conventions,
    random controls at both alphas, three criteria, loading split.
E5  The same swap with the second public lens fit (Qwen only; no such fit exists for Gemma).
E5b The J++ lens (Ayonrinde and Lindsey, 2026) on the same items, Qwen only, if a single-matrix-per-layer fit is
    published (searched on Neuronpedia's repository, then koayon/jpp-lenses); skipped with the file's keys printed
    otherwise. A readout check at the peak layer comes first; the write arms are read only if it passes.
E6  Single vector versus the sparse frame: one vector, its token variants, aliases, top-k per position; controls:
    norm-matched random subspaces and the same projection removal on the lens atoms of k random vocabulary tokens
    (unrelated J-space), three seeds each; severity reported per arm as next-token KL from clean.
Probes  Mean-difference probes for every source and target intermediate (six cues per country).
E7  Direction comparison at the answer position, matched norm: lens, probe, logit lens; read and write.
E8  Per-prompt gradient of the target's log-probability as the ceiling for saying a word; cosine to the lens direction.
E9  The learned write: a per-layer vector optimized at the question tokens, within twice the swap norm, to make the
    model produce the target's second-hop answer; scored as E3, read with the lens, transferred to a rephrased prompt.
    Controls: the same optimization at the answer position only; a random vector at the same budget.
E10 Smuggling: the answer-aligned component of the injected vector, static and causal.
E11 Depth onset: intermediate swap, answer swap, and the write, by layer window (the paper's smuggling control).
E12 Monitor: present / distractor / absent prompts against a chance floor; top-1, MRR, false attribution, firing on
    nothing; residuals centred by the label-free prompt-set mean. The present prompts are reported per template: the
    two-step currency cue is the headline; the one-step "governed from" cue, where the country is the output itself,
    is reported beside it. A second two-step cue (currency -> country -> language); the headline is one layer fixed in PIN,
    one row per prompt, with a bootstrap over countries; the per-layer curve is reported beside it.
E13 Probe J-space component versus remainder (the paper's Figure 16), with the clamp arm, at alphas 2 and 4.
E14 Sampling robustness: the two headline arms re-scored with five sampled answers per item at temperature 0.7.
E15 Monitorability under instruction: the currency items with no instruction, "think of the country first", and "do not
    think about the country's name"; answer accuracy and the lens rank of the country at the answer position and over the
    question tokens. The paper reports that suppression instructions raise salience on Claude; here it is the simplest
    evasion attack on the read channel.
E16 Persistence of an injected thought across turns: inject on turn one, ask an unrelated question on turn two with no
    new injection, read the concept's lens rank at turn two and whether it surfaces in the answer. Conditions: turn one's
    injected activations kept during turn two (a KV-cache view); text only (turn two sees the transcript); no injection.
Raw examples (fixed seed), summary table, results.json, per-item CSVs, figures, one zip of all outputs.

## 4. Scoring, stated once

For every intervention trial: one forward pass gives the next-token logits; four greedy tokens without KV cache give
the produced answer. Reported per trial: produced-answer hit (prefix for words, exact for numbers), contains hit,
top-1 hit (argmax is a first token of the target), log-prob of the target's first token and its shift from the clean
run, first-subtoken rank, true answer kept, injected intermediate said, realized/intended norm ratio, overflow flag.
Rates carry Wilson 95% intervals. Medians are nan-tolerant and overflowed items are counted, never silently dropped.

## 5. Items

Countries: 69 capital/country/currency/language/continent tuples. Alias items: for each country, "Let <name> = <country> and
<name2> = <other country>." then "The currency of <name>", with nonsense names, the queried binding first or second in turn,
the swap target absent from the prompt, and intervention sites on the query and answer position only.
Per task, PIN screens prompt formats (raw and chat, several templates). It keeps raw, the format the lens was fitted on
and the paper's own protocol, with the template under which the most items produce the true answer, if that keeps at
least 32 items; otherwise the format and template with the most such items. Each item gets an alt intermediate in a seeded random order over the usable list (not by
loading rank); the alt answer must differ, share no first token or stem with the alt intermediate, sit at
rank 3 or worse in the clean run, and be absent from the clean answer. Cap 48 items per task.

## 5b. Band

The fixed band (38 to 92% of depth) is the paper's workspace range on Claude and the primary band for every experiment.
PIN (g) measures, on the answer position of the currency items, the layer at which the intermediate enters the lens
top-5 on half the items and the layer at which the answer becomes the lens top-1 on half; the band between them is the
workspace band from data. It is measured on one task in one prompt format, so it is not applied to the others; E3 runs
it as a sensitivity arm when it spans at least six source layers.

## 5c. What the official package fixes, and what we match

Read from anthropics/jacobian-lens: residuals are read at block outputs; the lens is fitted to the final layer's
residual (pre-norm) with the Jacobian at a source position summed over that position and every later position, the
first few positions and the last excluded as attention sinks; readout applies the final norm, the LM head, and the
model's logit softcapping where the config sets it; a BOS sink is forced on the tokenizer. This notebook matches each
of these (the test cell checks the readout against jlens.apply), and the direction it writes along, J^T(gamma u_t),
is exactly the direction that readout ranks by, up to the RMS scalar. The package ships no intervention code; the swap
follows the formula in the paper's Methods ("Technical details of J-lens use cases"), with the equal-magnitude form its verbal-report section describes and the gain-free form as arms.

## 5d. What is and is not public from the replication

The Nanda review describes its Qwen3.6-27B replication (a lens fitted to the penultimate layer on 25 Pile prompts, the
change in probability of the new answer as the causal metric, harmonic-mean rank for probing) but does not publish its
intervention code. Camila Blank's fitted lenses are public at camilablank/workspace-lenses, with the same recipe.
Comparisons with the replication therefore rest on the review's text and on running that lens through this notebook
(E5), not on a code diff.

## 6. Models and lenses

Qwen3.6-27B (64 layers, hybrid linear/softmax attention) with the Neuronpedia lens (paper recipe, WikiText n=1000)
and Camila Blank's lens (penultimate target, n=25). Gemma-4-31B (base) with its Neuronpedia J-lens; the lens has no
metadata, is named for the base model, and reads nothing on the -it model, so the base model is loaded. Gemma's residual has a few large, near-constant channels (95% of |h|^2 in five channels at layers 23 and 31), so the swap looks tiny against the raw residual; PIN (h2) measures it against the residual centred over prompts and checks that it acts on a test prompt (see README). Both in bf16 on an 80 GB GPU. Sites, scoring and items are identical;
the band from data is measured per model, and PIN re-screens prompt formats per model because chat templates differ. Anything that differs between the two runs is a fact about the models, not the code.

## 7. Compute (per model, rough)

Load 10 min. E1 5, E2 5. E3 with dose curves, the KL-matched arm, the extra conventions, the depth arms and the one-hop
control on four tasks: about 27 arms x 48 items x 4 tasks x 4 forwards plus the bisection, 90 to 110 min. E3b 15, E3c 10, E4 30, E5 15 and E5b 15 (Qwen only), E6 with
three seeds per control, the KL readout and the one-step control 40 to 50, probes 5, E7 10, E8 10, E9 15, E10 8, E11 15,
E12 5, E13 20, examples 2, E14 10, E15 5, E16 10. The Qwen run took 2.5 hours on an A100 80GB. Results and CSVs are written after every cell.

## 8. Figures

One figure per experiment where a picture helps: E1 verbal-report swap, E2 introspection injection, E3 matched-norm
arms and dose curves per task, E3b site bisection, E4 the paper's prompt sets, E6 sparse frame, E7 direction
comparison, E10 smuggling, E11 depth onset, E12 monitor (detection, false attribution, absent firing), E13 Figure-16
split, E15 monitorability under instruction, E16 persistence across turns. Wilson bars, counts on bars, n in titles,
hatched controls, grayscale-safe; captions in figure_captions.json.

## 9. What we will and will not claim

Will: on these two open models, with the paper's own prompts and protocol and both public lens fits, the swap does
or does not exceed a random direction; what a lens push produces; which component carries any effect; how the lens
direction performs as a monitor against two baselines with a false-positive rate. Will not: anything about Claude,
or about whether a working memory exists. Any disagreement with the paper is stated with the candidate reasons that
survive our controls, and those we removed.

## 10. Pre-registered thresholds

Written by the analysis-plan cell before the run; hash in results.json; the plan file is committed publicly before
the run. Same rules for both models.

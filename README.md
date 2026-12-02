# Reading versus writing through the Jacobian lens

A matched-norm audit of the Jacobian lens (Gurnee et al., 2026) as a read channel and a write channel, on Qwen3.6-27B and Gemma-4-31B, with the paper's own prompts, protocol and two public lens fits, every trial scored three ways, and the paper's own write experiments run as positive controls.

## Layout
- `DESIGN.md` — claims under test, threats to validity and the control for each, experiments, scoring, items, band, models, compute, figures, what is and is not claimed.
- `notebooks/jlens_readwrite_qwen.ipynb`, `notebooks/jlens_readwrite_gemma.ipynb` — the study. One 80 GB GPU in bf16; the Qwen run took 2.5 hours on an A100 80GB. Identical cells; the Gemma copy sets `MODEL="gemma"` and skips E5 and E5b (no second public lens fit for Gemma).
- `cells/` — the notebook cells as plain files, for review and diffing.
- `scripts/merge_models.py` — the cross-model table and figure, built from `results/<model>/results.json`.
- `scripts/modal_run.py` — runs a notebook on a Modal A100 80GB (see below).
- `results/` — one folder per model with every output of a run (see `results/README.md`).

## Gemma-4-31B
The Gemma run uses the base checkpoint (`google/gemma-4-31B`): the public Neuronpedia lens has no metadata and is named for the base model, and on the -it checkpoint it reads the intermediate on at most 6% of items at any layer. Base prompts are raw completions, so the chat-format arms do not run. Before the run, the swap looked tiny against the raw residual (0.02 to 0.06% at layers 31 and 50), because 72 to 96% of Gemma's |h|^2 sits in five near-constant channels at layers 23, 31 and 50. A check added to PIN after an outside review, `(h2)`, measured it against the residual centred over prompts (14% at layer 23, 1.1% at layer 31, 0.6% at layer 50) and on a test prompt: a band-wide France to Japan swap on "The capital of France is" moved " Tokyo" from rank 68 to rank 0, with realized/intended 1.000, while a random direction at the same norm moved it to rank 38. The gain-folded lens vector stays the write direction, as on Qwen, so writes stay aligned with the readout; the gain-free form J^T u is reported alongside it where the Qwen run reports it.

## Running
Top to bottom. Nothing below cell 2b runs if a test fails. Every constant is in `CONFIG` (cell 2) and recorded in `results.json`. The analysis plan and its thresholds are written to disk and hashed before any experiment runs, and `ANALYSIS_PLAN.json` is committed to this repository before the run. The paper's fixed band is the primary band; PIN also measures the workspace band per model as a sensitivity arm and selects the highest-loading items; E3c runs the complement when the screen leaves items over. Outputs are saved to a folder named for the model: on Colab in Google Drive, on Modal in the attached volume.

## Running on Modal
`scripts/modal_run.py` runs a notebook's code cells unchanged on a Modal A100 80GB and saves every output to the Modal volume `jlens`. The `check` stage runs the plan, tests and PIN; the `full` stage runs everything and stops before any experiment unless the plan it writes is byte-identical to `results/<model>/ANALYSIS_PLAN.json` in this repository.
```
modal run scripts/modal_run.py --model qwen --stage check
modal deploy scripts/modal_run.py
python -c "import modal; modal.Function.from_name('jlens-readwrite','run').spawn('qwen','full')"
modal volume get jlens jlens_readwrite_qwen .
```
The full stage is started with `deploy` and `spawn` so it keeps running when the local machine sleeps.

## What a run produces
`results.json` (every table, configuration, provenance, elapsed minutes per cell, row reports), `items.json`, `ANALYSIS_PLAN.json`, `rows_*.csv` (one row per item and arm; every number in the summary can be recomputed from them), `SUMMARY.txt` (interval-separation verdicts, paired bootstrap differences, bootstrap intervals on medians), `figure_captions.json`, the figures as PNG and PDF, and `outputs_<model>.zip` holding all of it.

## Conventions matched to the official package
Residuals read at block outputs; final norm, LM head and logit softcapping applied in the official order; BOS sink forced on the tokenizer; readout checked against `jlens.apply` in the test cell. The write direction J^T(gamma u_t) is the direction the readout ranks by. The swap follows the formula in the paper's Methods ("Technical details of J-lens use cases"), with the equal-magnitude form its verbal-report section describes and the gain-free form as arms.

## Sources
Gurnee et al., "Verbalizable Representations Form a Global Workspace in Language Models" (Anthropic, 2026) and `anthropics/jacobian-lens`. Neel Nanda, "A Review of Anthropic's Global Workspace Paper" (2026), with the Qwen3.6-27B replication by Camila Blank and Agam Bhatia; Camila Blank's lens fits at `camilablank/workspace-lenses`. Neuronpedia's lenses at `neuronpedia/jacobian-lens`. Mazaheri, "Gathered, Not Admitted" (2026). Flo, "Worse Than Random: J-Space Ablation Is Anti-Selective at Every Measured Qwen3 Scale" (NeurIPS 2026 workshop), on the specificity of J-space ablation.

## License and citation
MIT (see `LICENSE`). Citation details are in `CITATION.cff`.

# Runs a study notebook on a Modal A100 80GB, cell by cell, in one Python process, with every output saved to the
# Modal volume "jlens" (folder jlens_readwrite_<model>). The code executed is the notebook's own code cells, unchanged.
#
#   modal run scripts/modal_run.py --model qwen --stage check            # cells 0-3: plan, tests, PIN (~20 min)
#   modal run --detach scripts/modal_run.py --model qwen --stage full    # everything; first checks the committed plan
#
# "check" stops after PIN. "full" runs every cell, and right after the plan cell compares the plan it wrote, byte for
# byte, with results/<model>/ANALYSIS_PLAN.json in the public repository; if they differ, it stops before any experiment.
# Download outputs with:  modal volume get jlens jlens_readwrite_<model> ./results/<model>
import os, sys, json, time, traceback, urllib.request
import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB_RAW = "https://raw.githubusercontent.com/kavyanshshakya/jlens-readwrite/main"
VOL_MOUNT = "/mnt/jlens"

app = modal.App("jlens-readwrite")
vol = modal.Volume.from_name("jlens", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch", "transformers", "accelerate", "huggingface_hub", "safetensors", "numpy", "scipy",
                 "matplotlib", "bitsandbytes>=0.46.1", "einops", "git+https://github.com/anthropics/jacobian-lens")
                 # einops: required by the mamba-ssm hub kernel that transformers loads for Qwen3.6's linear-attention layers
    .env({"HF_HOME": f"{VOL_MOUNT}/hf_cache", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(os.path.join(REPO_ROOT, "notebooks"), "/repo/notebooks")
)


class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s); st.flush()
    def flush(self):
        for st in self.streams: st.flush()


@app.function(image=image, gpu="A100-80GB", volumes={VOL_MOUNT: vol}, timeout=10 * 3600, memory=65536)
def run(model: str, stage: str):
    import torch
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)}, {gb:.0f} GB")
    if gb < 70:
        raise RuntimeError("got a GPU with less than 70 GB; the study needs an 80 GB card in full bf16, stopping")
    out_dir = f"{VOL_MOUNT}/jlens_readwrite_{model}"
    os.makedirs(out_dir, exist_ok=True); os.makedirs(f"{VOL_MOUNT}/hf_cache", exist_ok=True)
    nb = json.load(open(f"/repo/notebooks/jlens_readwrite_{model}.ipynb"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    logf = open(f"{out_dir}/run_log_{stage}.txt", "a")
    sys.stdout = _Tee(sys.__stdout__, logf); sys.stderr = _Tee(sys.__stderr__, logf)
    print(f"\n===== stage {stage}, {model}, started {time.ctime()} =====")
    G = {"__name__": "__main__"}
    t0 = time.time()
    for src in cells:
        head = src.splitlines()[0]
        print(f"\n----- {head}   [{(time.time() - t0) / 60:.1f} min] -----")
        try:
            exec(compile(src, head, "exec"), G)
        except Exception:
            traceback.print_exc(); print(f"\nSTOPPED: the cell '{head}' raised an error (see above)")
            vol.commit(); raise
        if head.startswith("# 1. "):
            os.chdir(out_dir)                      # all outputs in the volume folder, whatever cell 1 chose
            print("Saving all outputs to:", os.getcwd())
        if head.startswith("# 2a. "):
            written = open(os.path.join(out_dir, "ANALYSIS_PLAN.json"), "rb").read()
            if stage == "full":
                url = f"{GITHUB_RAW}/results/{model}/ANALYSIS_PLAN.json"
                try:
                    committed = urllib.request.urlopen(url, timeout=60).read()
                except Exception as e:
                    vol.commit(); raise RuntimeError(f"could not fetch the committed plan from {url}: {e!r}; stopping before any experiment")
                if committed != written:
                    vol.commit(); raise RuntimeError("the plan written now differs from the committed ANALYSIS_PLAN.json; stopping before any experiment")
                print(f"plan check: identical to the committed plan at {url}")
        vol.commit()                               # make every cell's outputs durable as soon as it finishes
        if stage == "check" and head.startswith("# 3. PIN"):
            print("\n===== check stage complete: download ANALYSIS_PLAN.json, commit it, then run the full stage =====")
            break
    else:
        print(f"\n===== full run complete in {(time.time() - t0) / 3600:.2f} h =====")
    vol.commit()


@app.local_entrypoint()
def main(model: str = "qwen", stage: str = "check"):
    assert model in ("qwen", "gemma"), "model must be qwen or gemma"
    assert stage in ("check", "full"), "stage must be check or full"
    run.remote(model, stage)

# 1. Model and lens
# Loads the subject model (MODEL = "qwen" or "gemma") and its Neuronpedia Jacobian lens. The lens application
# path is verified against the official jlens.apply in the test cell, so the readout used everywhere below is
# the one the lens authors define, including the final normalization.
import os, json, torch, transformers
from jlens import JacobianLens
from huggingface_hub import list_repo_files, hf_hub_download
MODEL="qwen"        # "qwen" -> Qwen/Qwen3.6-27B ; "gemma" -> google/gemma-4-31B, the base model (both have Neuronpedia J-lenses)
LENS_REPO="neuronpedia/jacobian-lens"
# outputs (the plan file, results.json, CSVs, figures, the zip) go to a folder named for the model that survives the
# runtime: on Colab a Google Drive folder; on Modal the first volume attached under /mnt; otherwise the
# current folder
try:
    from google.colab import drive
    drive.mount("/content/drive"); OUT_DIR=f"/content/drive/MyDrive/jlens_readwrite_{MODEL}"
    os.makedirs(OUT_DIR,exist_ok=True); os.chdir(OUT_DIR)
except ImportError:
    try:
        vols=[os.path.join("/mnt",d) for d in sorted(os.listdir("/mnt")) if os.path.isdir(os.path.join("/mnt",d))] if os.path.isdir("/mnt") else []
        if vols: OUT_DIR=os.path.join(vols[0],f"jlens_readwrite_{MODEL}"); os.makedirs(OUT_DIR,exist_ok=True); os.chdir(OUT_DIR)
    except OSError: pass
print("Saving all outputs to:",os.getcwd())
if MODEL=="qwen":
    MODEL_ID="Qwen/Qwen3.6-27B"; LENS_FILE="qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt"
else:
    MODEL_ID="google/gemma-4-31B"; LENS_DIR="gemma-4-31b"   # base model: the lens is named for it, and on the -it model it reads nothing (check stage, 2 Dec 2026)
    files=list_repo_files(LENS_REPO)
    cand=[f for f in files if LENS_DIR in f.lower() and f.endswith(".pt") and not any(x in f.lower() for x in ("jpp","rlens","r-lens"))]   # the plain J-lens only
    cand=[f for f in cand if "/jlens/" in f.lower()] or cand
    assert cand, f"no lens file containing '{LENS_DIR}' in {LENS_REPO}; available top-level folders: {sorted({f.split('/')[0] for f in files})}"
    LENS_FILE=sorted(cand,key=lambda f:("n1000" not in f,len(f)))[0]
    metas=[f for f in files if LENS_FILE.rsplit('/',1)[0] in f and f.endswith(".json")]
    for mf in metas:
        try:
            m=json.load(open(hf_hub_download(LENS_REPO,mf))); MODEL_ID=m.get("model_name") or m.get("source_model") or MODEL_ID; break
        except Exception: pass
    # the lens must be fitted on the checkpoint we load: the model id follows the lens's own metadata. Say which one it is.
    print(f"Gemma lens {LENS_FILE} | metadata files: {metas or 'none'} | model loaded: {MODEL_ID}"
          +("" if metas else "  WARNING: no metadata, so the lens's checkpoint (-it or base) is unverified"))
    if not MODEL_ID.lower().endswith("-it"): print("  NOTE: the lens was fitted on the base model, so the base model is loaded; E16 and chat-mode prompts need a chat template")
QUANT_4BIT=False   # False: full bf16 weights (needs an 80 GB GPU). True: nf4 4-bit weights with bf16 compute (fits 40 GB).
tok=transformers.AutoTokenizer.from_pretrained(MODEL_ID)
if QUANT_4BIT:
    bnb=transformers.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL_ID,quantization_config=bnb,device_map="cuda",dtype=torch.bfloat16)
else:
    hf=transformers.AutoModelForCausalLM.from_pretrained(MODEL_ID,device_map="cuda",dtype=torch.bfloat16)
hf.eval()
lens=JacobianLens.from_pretrained(LENS_REPO,filename=LENS_FILE)
model=jlens.from_hf(hf,tok)
print("lens:",LENS_FILE)
print("loaded:",hf.__class__.__name__)

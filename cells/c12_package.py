# 23. Package the run
# Zips everything the run produced into one file next to the notebook, so nothing is lost when the runtime ends:
# results.json, items.json, ANALYSIS_PLAN.json, SUMMARY.txt, requirements.txt, figure_captions.json, every rows_*.csv
# and every figure (PNG and PDF). On Colab the file is also offered for download.
import glob, os, zipfile, json
tag=MODEL_ID.split("/")[-1].lower(); name=f"outputs_{tag}.zip"
files=sorted(set(glob.glob("results.json")+glob.glob("items.json")+glob.glob("ANALYSIS_PLAN.json")+glob.glob("SUMMARY.txt")+glob.glob("requirements.txt")
                 +glob.glob("figure_captions.json")+glob.glob("rows_*.csv")+glob.glob("fig*.png")+glob.glob("fig*.pdf")+glob.glob("cross_model*.p*")))
with zipfile.ZipFile(name,"w",zipfile.ZIP_DEFLATED) as z:
    for f in files: z.write(f,arcname=f"{tag}/{f}")
print(f"{name}: {len(files)} files, {os.path.getsize(name)/1e6:.1f} MB")
for f in files: print("  ",f)
try:
    from google.colab import files as _files; _files.download(name)
except Exception: print("download it from the file pane (not on Colab, or download blocked)")

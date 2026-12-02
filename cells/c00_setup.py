# 0. Environment
# Installs bitsandbytes, scipy and the official jacobian-lens package, plus any of the usual libraries the runtime
# lacks (Colab has them; a plain Jupyter image such as Modal's may not). No experiment logic here.
import subprocess, sys, importlib.util
subprocess.run([sys.executable,"-m","pip","install","-q","-U","bitsandbytes>=0.46.1","scipy"],check=False)
for mod,pkg in (("torch","torch"),("transformers","transformers"),("accelerate","accelerate"),("huggingface_hub","huggingface_hub"),
                ("safetensors","safetensors"),("numpy","numpy"),("matplotlib","matplotlib")):
    if importlib.util.find_spec(mod) is None: subprocess.run([sys.executable,"-m","pip","install","-q",pkg],check=False)
try:
    import jlens
except Exception:
    subprocess.run([sys.executable,"-m","pip","install","-q","git+https://github.com/anthropics/jacobian-lens"],check=False)
    import jlens
print("deps ready")

"""Build a self-contained private Kaggle kernel from the three local modules."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL = r"""
import os,sys,subprocess,tempfile,tarfile,time
from pathlib import Path
os.environ.update(HF_HUB_DISABLE_XET="1",HF_HUB_DISABLE_PROGRESS_BARS="1",OMP_NUM_THREADS="1",
    HF_HUB_DOWNLOAD_TIMEOUT="600",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
subprocess.run([sys.executable,"-m","pip","install","-q","transformers==5.24.1","tokenizers==0.23.3",
    "peft==0.22.0","accelerate==1.16.0","bitsandbytes==0.51.0"],check=True)
from huggingface_hub import snapshot_download
cards=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True).splitlines()
print("GPUs",cards,flush=True)
world=min(2,len(cards))
assert world
with tempfile.TemporaryDirectory() as work:
    os.chdir(work)
    sys.path.insert(0,work)
    for file,content in SOURCES.items():
        Path(file).write_text(content)
    from price import MODEL,REVISION
    for attempt in range(4):
        try:
            snapshot_download(MODEL,revision=REVISION,allow_patterns=["*.json","*.safetensors","*.jinja","*.txt"],max_workers=4)
            break
        except Exception as e:
            if attempt==3: raise
            print("download retry",type(e).__name__,flush=True)
            time.sleep(10)
    print("model downloaded",flush=True)
    os.environ["HF_HUB_OFFLINE"]="1"
    with tarfile.open(next(Path('/kaggle/input').rglob("tokens.bin"))) as bundle:
        bundle.extractall(work,filter="data")
    jobs=[subprocess.Popen([sys.executable,"-u","train.py",str(i),str(world)],
          env={**os.environ,"CUDA_VISIBLE_DEVICES":str(i)}) for i in range(world)]
    while any(job.poll() is None for job in jobs):
        if any(job.poll() not in (0,None) for job in jobs):
            for job in jobs:
                if job.poll() is None: job.terminate()
            break
        time.sleep(3)
    codes=[j.wait() for j in jobs]
    if any(codes): raise RuntimeError(f"GPU exit codes {codes}")
"""
if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    sources = {x: (HERE / x).read_text() for x in ("price.py", "engine.py", "train.py")}
    (dest / "run.py").write_text("SOURCES=" + repr(sources) + "\n" + KERNEL)
    (dest / "kernel-metadata.json").write_text(
        (HERE / "kernel-metadata.json").read_text()
    )

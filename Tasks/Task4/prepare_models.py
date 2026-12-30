"""Kaggle-only: download and verify the exact historical checkpoint."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess
from pathlib import Path

REPO="bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF"
FILENAME="Qwen_Qwen3-4B-Instruct-2507-Q8_0.gguf"
REVISION="ae44f08e1392f39c0e474af10c3ff8355c8b6688"
MODEL_SHA="260b5b5b6ad73e44df81a43ea1f5c11c37007b6bac18eb3cd2016e8667c19662"
MODEL_BYTES=4280405216
BASE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
ENGINE_TAG="v1.2.0"
ENGINE_COMMIT="7b923e60af99239b876f33c192b736623ab573cf"
CTX=16384
BATCH=512
UBATCH=256

def sha256(path):
    digest=hashlib.sha256()
    with open(path,"rb") as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b""): digest.update(b)
    return digest.hexdigest()

def download(dest):
    from huggingface_hub import hf_hub_download
    folder=Path(dest)/"generation"
    folder.mkdir(parents=True,exist_ok=True)
    path=Path(hf_hub_download(repo_id=REPO,filename=FILENAME,revision=REVISION,local_dir=folder))
    if path.stat().st_size!=MODEL_BYTES or sha256(path)!=MODEL_SHA:
        raise RuntimeError("GGUF does not match historical model bytes; do not change weights silently.")
    source={"repo":REPO,"filename":FILENAME,"revision":REVISION,"sha256":MODEL_SHA,"size_bytes":MODEL_BYTES}
    (folder/"source.json").write_text(json.dumps(source,indent=2)+"\n")
    print(f"Verified {path} @ {REVISION}")
    return path

def seal(dest,engine_dir,out,*,gpu_name,gpu_memory,threads):
    engine_dir=Path(engine_dir).resolve()
    exe=engine_dir/"build/bin/llama-server"
    commit=subprocess.check_output(["git","-C",str(engine_dir),"rev-parse","HEAD"],text=True).strip()
    if commit!=ENGINE_COMMIT: raise RuntimeError(f"Expected {ENGINE_COMMIT}, got {commit}")
    if subprocess.check_output(["git","-C",str(engine_dir),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise RuntimeError("Modified llama.cpp tracked files")
    path=(Path(dest)/"generation"/FILENAME).resolve()
    if path.stat().st_size!=MODEL_BYTES or sha256(path)!=MODEL_SHA: raise RuntimeError("GGUF hash mismatch")
    runtime={"context":CTX,"parallel":1,"gpus":1,"gpu_family":gpu_name,"gpu_memory_mib":int(gpu_memory),
             "gpu_layers":"all","split_mode":"none","flash_attention":"off","reasoning":"off","context_shift":False,
             "cpu_threads":int(threads),"batch":BATCH,"ubatch":UBATCH,"platform":"Kaggle","cuda_arch":75}
    manifest={"models":{"generation":{"repo":REPO,"filename":FILENAME,"revision":REVISION,"base_model":BASE_MODEL,
              "path":str(path),"sha256":MODEL_SHA,"size_bytes":MODEL_BYTES,"alias":f"{path.stem}-{MODEL_SHA[:12]}"}},
              "engine":{"commit":commit,"server_sha256":sha256(exe)},"runtime":runtime}
    out=Path(out)
    if out.exists() and json.loads(out.read_text())!=manifest:
        raise RuntimeError("Manifest already seals another runtime. Preserve it and use a fresh working directory/tag.")
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest,indent=2)+"\n"); os.replace(tmp,out)
    return manifest

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("action",choices=["download","seal"])
    ap.add_argument("--models-dir",type=Path,required=True)
    ap.add_argument("--engine-dir",type=Path); ap.add_argument("--manifest",type=Path,default=Path("models.kaggle.json"))
    ap.add_argument("--gpu-name"); ap.add_argument("--gpu-memory",type=int); ap.add_argument("--threads",type=int)
    a=ap.parse_args()
    if a.action=="download": download(a.models_dir)
    else:
        if not a.engine_dir or not a.gpu_name or not a.gpu_memory or not a.threads: ap.error("seal needs --engine-dir, --gpu-name, --gpu-memory, --threads")
        print(json.dumps(seal(a.models_dir,a.engine_dir,a.manifest,gpu_name=a.gpu_name,gpu_memory=a.gpu_memory,threads=a.threads),indent=2))

"""Lane 07 (rented box): the Modal app. vLLM 0.34.0 on one Nvidia L4 behind Modal's web endpoint (`@modal.web_server`).

  M=~/.venvs/modal-cli/bin/modal
  $M run scripts/lane07_modal.py::download      # CPU only: weights at the pinned revision into the lane's Volume
  $M serve scripts/lane07_modal.py              # ephemeral app; driven by scripts/lane07_drive.py, which stops it

Two web functions, one per arm, each max_containers=1, min_containers=0, a short scaledown window and hard timeouts:
  serve_fp8  arm F: --quantization fp8 (online W8A8 FP8 on Ada; the nearest build to the laptop's 8-bit champion)
  serve_bf16 arm B: the unquantised checkpoint
Both require Modal proxy auth (a workspace proxy token, sent as `Authorization: Bearer <id>.<secret>`), so a request
without the token is refused at Modal's proxy and never starts a GPU container.

Before vLLM starts, each container measures the GPU's memory bandwidth (device-to-device copy, torch, CUDA events)
and writes it with `nvidia-smi` facts to the Volume (probe-<arm>-<utc>.json): the ceiling of protocol rule 1.
Server flags follow lane 22's S1 (scripts/lane22_server.py) so the prompt is the lab's, token for token.
"""
import json
import os
import subprocess
import time

import modal

APP = "inf07-rented-box"
MODEL = "google/gemma-4-E4B-it"
REV = "fee6332c1abaafb77f6f9624236c63aa2f1d0187"   # the revision mlx-community converted the laptop packs from
SERVED = "gemma-4-e4b-it"
VLLM = "0.34.0"
GPU = "L4"
CPU, MEM_MB = 4.0, 16384

vol = modal.Volume.from_name("inf07-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM}", "huggingface_hub")
    .env({"HF_HOME": "/w/hf", "VLLM_CACHE_ROOT": "/w/vllm-cache", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
          "PYTHONUNBUFFERED": "1",
          # flashinfer JIT-compiles its sampler with the pip nvcc, whose headers do not match (first fp8 start, 8 Dec,
          # docs/probes/rented-box/start-failures.md); greedy decoding needs no top-k/top-p kernel
          "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)
app = modal.App(APP)


@app.function(image=image, volumes={"/w": vol}, cpu=2.0, memory=4096, timeout=1800, max_containers=1)
def download():
    from huggingface_hub import snapshot_download
    t0 = time.time()
    path = snapshot_download(MODEL, revision=REV)
    vol.commit()
    files = {f: os.path.getsize(os.path.join(path, f)) for f in sorted(os.listdir(path))}
    return {"path": path, "revision": REV, "files": files, "seconds": round(time.time() - t0, 1)}


def bandwidth_probe(arm):
    import torch
    t0 = time.time()
    n = 1 << 30                                     # 1 GiB per buffer, far above the L4's 48 MB L2
    a = torch.empty(n, dtype=torch.uint8, device="cuda")
    b = torch.empty_like(a)
    a.fill_(1)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    samples = []
    for _ in range(30):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); b.copy_(a); e.record(); torch.cuda.synchronize()
        samples.append(2 * n / (s.elapsed_time(e) / 1e3) / 1e9)   # read + write bytes per second, GB/s (1e9)
    del a, b
    torch.cuda.empty_cache()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.memory,"
                          "clocks.max.sm,pci.bus_id", "--format=csv,noheader"], capture_output=True, text=True).stdout
    samples.sort()
    out = {"arm": arm, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method":
           "torch device-to-device copy of a 1 GiB uint8 buffer, 30 timed copies after 5 warm-up, CUDA events; "
           "GB/s = 2 x bytes / seconds (read + write), 1 GB = 1e9 bytes",
           "samples_gbps": [round(x, 2) for x in samples], "median_gbps": round(samples[len(samples) // 2], 2),
           "nvidia_smi": smi.strip(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "probe_seconds": round(time.time() - t0, 2)}
    os.makedirs("/w/probes", exist_ok=True)
    with open(f"/w/probes/probe-{arm}-{out['utc']}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    vol.commit()
    print("BANDWIDTH_PROBE " + json.dumps(out), flush=True)


def serve_cmd(arm):
    cmd = ["vllm", "serve", MODEL, "--revision", REV, "--served-model-name", SERVED,
           "--host", "0.0.0.0", "--port", "8000",
           "--max-model-len", "16384", "--no-enable-prefix-caching", "--generation-config", "vllm", "--seed", "0",
           "--chat-template-content-format", "string",
           "--default-chat-template-kwargs", '{"enable_thinking": true}',
           "--language-model-only"]
    if arm == "fp8":
        cmd += ["--quantization", "fp8"]
    else:
        # bf16 at vLLM's defaults did not start on the L4 (8 Dec 17:57, docs/probes/rented-box/start-failures.md):
        # 14.51 GiB weights + 5.23 GiB profiled activation left no KV after CUDA graphs. Fewer sequences shrink the
        # sampler's profiled logits and the graph set; concurrency 1 never uses more than one sequence.
        # second try (18:09) with that alone: 14.2 GiB + 5.28 GiB activation, same refusal; vLLM's own advice was an
        # explicit pool, so the third start sets 2 GiB (lane 22 set the same flag on the laptop)
        cmd += ["--max-num-seqs", "8", "--kv-cache-memory-bytes", str(2 * 1024 ** 3)]
    return cmd


def start(arm):
    bandwidth_probe(arm)
    cmd = serve_cmd(arm)
    print("SERVE_CMD " + json.dumps(cmd), flush=True)
    subprocess.Popen(cmd, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})


FN = dict(image=image, gpu=GPU, cpu=CPU, memory=MEM_MB, volumes={"/w": vol}, timeout=900, startup_timeout=1200,
          min_containers=0, max_containers=1, scaledown_window=120)


@app.function(**FN)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=1200, requires_proxy_auth=True)
def serve_fp8():
    start("fp8")


@app.function(**FN)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=1200, requires_proxy_auth=True)
def serve_bf16():
    start("bf16")

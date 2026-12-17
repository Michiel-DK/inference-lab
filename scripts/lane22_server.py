"""Lane 22 (vllm-metal): start and stop a local OpenAI-compatible server, watch its memory and the swap (stdlib only).

Two servers, both bound to 127.0.0.1 only, each started in its own session and stopped by process group:
  vllm  `vllm serve` from the lane venv (~/.venvs/lab-inf-22: vllm 0.34.0 + vllm-metal 0.34.0, mlx 0.32.4)
  mlx   `mlx_lm.server` from the lab env (mlx 0.32.2 / mlx-lm 0.31.3), the L-mlx arm of the 4 Dec note

Memory: every 2 s the watcher sums the RSS of every process in the server's process group (`ps -o rss`); it keeps
the peak. That is resident memory as macOS reports it, not mx.get_peak_memory(); it is never compared with the lab's
peak_memory_gb. The swap watchdog stops the server (and flags the arm) if `vm.swapusage` used grows by more than
2 GB over its value when the server started.
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

VENV = Path.home() / ".venvs" / "lab-inf-22"
LAB_PY = Path(os.environ.get("LAB_PY", "python3"))   # the lab env's python (requirements.txt pins); set LAB_PY if it is not the first python3 on PATH
SWAP_STOP_MB = 2048.0
KV_POOL_BYTES = 2 * 1024 ** 3          # Model A: 2 GiB explicit pool (lane 20's read, section 2 row 5)
MAX_MODEL_LEN = 16384                  # lane 02's longest call: 8,935 prompt + 4,096 generated tokens


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", out).group(1))


def group_rss_mb(pgid):
    out = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True).stdout
    kb = sum(int(r) for g, r in (ln.split() for ln in out.splitlines() if ln.strip()) if int(g) == pgid)
    return kb / 1024.0


def command(kind, model, port, kv_bytes=KV_POOL_BYTES, max_len=MAX_MODEL_LEN):
    if kind == "vllm":
        return [str(VENV / "bin" / "vllm"), "serve", model, "--host", "127.0.0.1", "--port", str(port),
                "--max-model-len", str(max_len), "--kv-cache-memory-bytes", str(kv_bytes),
                "--no-enable-prefix-caching", "--generation-config", "vllm", "--seed", "0",
                # the lab's prompt, token for token: string content (the "openai" parts format makes Gemma 4's template
                # append a space after the system text) and thinking on, as mlx-lm's TokenizerWrapper defaults it
                # (enable_thinking = has_thinking); checked on all 83 requests by scripts/lane22_tokens.py
                "--chat-template-content-format", "string",
                "--default-chat-template-kwargs", '{"enable_thinking": true}']
    if kind == "mlx":
        return [str(LAB_PY), "-m", "mlx_lm.server", "--model", model, "--host", "127.0.0.1", "--port", str(port),
                "--temp", "0.0", "--prompt-cache-size", "0"]
    raise ValueError(kind)


def server_env(kind):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
           "DO_NOT_TRACK": "1", "PYTHONUNBUFFERED": "1"}
    if kind == "vllm":
        env["VLLM_METAL_MULTIMODAL_MODE"] = "text-only"     # Gemma 4: no vision/audio sidecar (lane 20 read, row 5)
    return env


class Server:
    def __init__(self, kind, model, port, log_path, **kw):
        self.kind, self.model, self.port, self.log_path = kind, model, port, Path(log_path)
        self.cmd = command(kind, model, port, **kw)
        self.proc = None
        self.peak_rss_mb = 0.0
        self.swap_base = self.swap_peak = None
        self.swap_stopped = False
        self._stop = threading.Event()
        self._t = None

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, ready_timeout=900):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.swap_base = self.swap_peak = swap_used_mb()
        fh = open(self.log_path, "w")
        fh.write("# " + " ".join(self.cmd) + "\n"); fh.flush()
        self.proc = subprocess.Popen(self.cmd, stdout=fh, stderr=subprocess.STDOUT, env=server_env(self.kind),
                                     start_new_session=True)
        self._t = threading.Thread(target=self._watch, daemon=True)
        self._t.start()
        t0 = time.time()
        while time.time() - t0 < ready_timeout:
            # every failure path stops the whole group BEFORE raising: on 4 Dec the Model B gate raised while the
            # watcher thread still waited to escalate SIGTERM to SIGKILL, and the API server process outlived the script
            if self.proc.poll() is not None:
                self.stop()
                raise RuntimeError(f"{self.kind} server exited {self.proc.returncode} before ready; log {self.log_path}")
            if self.swap_stopped:
                self.stop()
                raise RuntimeError("swap stop fired while the server was loading")
            try:
                with urllib.request.urlopen(self.base_url + "/models", timeout=5) as r:
                    if r.status == 200:
                        self.ready_s = time.time() - t0
                        return json.loads(r.read())
            except Exception:
                pass
            time.sleep(2)
        self.stop()
        raise RuntimeError(f"{self.kind} server not ready after {ready_timeout} s; log {self.log_path}")

    def _watch(self):
        while not self._stop.is_set():
            try:
                self.peak_rss_mb = max(self.peak_rss_mb, group_rss_mb(self.proc.pid))
                used = swap_used_mb()
                self.swap_peak = max(self.swap_peak, used)
                if used - self.swap_base > SWAP_STOP_MB:
                    print(f"SWAP STOP: used {used:.0f} MB, base {self.swap_base:.0f} MB", file=sys.stderr, flush=True)
                    self.swap_stopped = True
                    try:                         # SIGTERM now; the caller's stop() waits and escalates to SIGKILL
                        os.killpg(self.proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    return
            except Exception as exc:          # a watcher fault must not pass silently
                print(f"watcher: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self._stop.wait(2)

    def _kill(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=30)
            except ProcessLookupError:
                pass

    def stop(self):
        self._stop.set()
        self._kill()
        if self._t:
            self._t.join(timeout=10)
        # nothing of the group may survive (lane calibrated-4bit lesson: kill the group, not the parent)
        left = group_rss_mb(self.proc.pid) if self.proc else 0.0
        return {"kind": self.kind, "model": self.model, "cmd": self.cmd, "peak_group_rss_mb": round(self.peak_rss_mb, 1),
                "swap_base_mb": self.swap_base, "swap_peak_mb": self.swap_peak,
                "swap_growth_mb": round(self.swap_peak - self.swap_base, 1), "swap_stopped": self.swap_stopped,
                "group_rss_after_stop_mb": left, "ready_s": getattr(self, "ready_s", None)}


def pool_lines(log_path):
    """The startup lines that say what the KV pool and the multimodal mode came out as (read, not parsed into numbers)."""
    keep = re.compile(r"(KV cache|kv cache|num_gpu_blocks|GPU blocks|multimodal|text-only|Multimodal|memory|Memory)")
    return [ln.rstrip() for ln in Path(log_path).read_text(errors="replace").splitlines() if keep.search(ln)][:40]

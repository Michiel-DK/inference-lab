"""Lane gsm8k-quant: one arm-run = one lm_eval v0.4.9.2 process over GSM8K's 1,319 test questions, one request at a time.

  run    --arm G|M4|M8 --sit N [--limit N] [--stop-at HH:MM]
         lm_eval --model local-chat-completions (num_concurrent=1) --tasks gsm8k --apply_chat_template --log_samples
         --use_cache <run dir>/cache/lm --seed 0,1234,1234,1234, from the venv ~/.cache/lab-envs/lm-eval-0.4.9.2, offline.
         Run dir: ~/.cache/lab-envs/gsm8k-quant/<arm>-sit<N>/ (one cache per arm and sit, outside every checkout). The settings
         file there fixes what the run is; a second start with other settings is refused (exit 3). A stopped run resumes
         from its cache: start the same command again. A full run writes docs/probes/gsm8k-quant/rows/<arm>-sit<N>.jsonl and
         checks that the rows' scores equal the two exact_match values lm_eval printed.
         M4/M8: starts mlx_lm's server on 127.0.0.1:18431 with the pack's snapshot, offline, --prompt-cache-size 0, keeps its
         process number and stops that number at the end. G: starts nothing, checks LLAMA_ARG_CACHE_RAM=0 on Ollama's
         server (standing rule 7), ends with `ollama stop llama31-kurt-q4_0`.
  smoke  --arm G|M4|M8 [--doc 0] [--raw]
         sends the recorded messages of one doc id (docs/probes/gsm8k-quant/smoke-doc<id>.json) straight to the arm's
         endpoint with the run's own settings, after a fresh load, and prints usage.prompt_tokens, usage.completion_tokens
         and the sha256 of the answer; appends the line to ~/.cache/lab-envs/gsm8k-quant/smoke/<arm>.jsonl.
         --raw sends the packs' rendered text of that doc instead (G: /api/generate with raw true; MLX: /v1/completions),
         so a chat answer equal to the raw answer shows the chat path rendered the same text (a token count alone cannot
         tell "26 Jul 2024" from another date).

Exit codes: 0 done, 3 refused (settings differ, rule 7, missing venv), 4 stopped by --stop-at, 5 lm_eval failed,
6 rows do not equal lm_eval's printed scores. Never stops a process by name: only the numbers it started.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsm8k_quant_common as C  # noqa: E402

STOP = ["Question:", "</s>", "<|im_end|>"]  # what lm_eval v0.4.9.2 sends for gsm8k (recorded, prompts-summary.json)


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- settings

def identity(arm: str, sit: int, base_url: str, model: str) -> dict:
    """What a run is. A run directory made with another identity is refused."""
    return {
        "arm": arm, "sit": sit, "base_url": base_url, "model": model, "model_id": C.arm_model_id(arm),
        "lm_eval": C.LM_EVAL_VERSION, "backend": "local-chat-completions", "num_concurrent": 1,
        "task": "gsm8k", "apply_chat_template": True, "fewshot_as_multiturn": False, "seed": C.SEED,
        "gsm8k_revision": C.GSM8K_REVISION,
    }


def check_settings(run_dir: Path, ident: dict) -> Path:
    path = run_dir / "settings.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get("identity", {}).get(k), v) for k, v in ident.items()
                if old.get("identity", {}).get(k) != v}
        if diff:
            raise SystemExit(f"refused: {run_dir} was made with other settings: {diff}")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"identity": ident, "starts": []}, indent=1) + "\n")
    return path


def versions() -> dict:
    out = {"python_lm_eval": str(C.LM_EVAL_PY)}
    try:
        out["ollama"] = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:  # noqa: BLE001
        out["ollama"] = f"unavailable: {e}"
    try:
        out["mlx"] = subprocess.run([str(C.LAB_PY), "-c", "import mlx.core as m, mlx_lm; print(m.__version__, mlx_lm.__version__)"],
                                    capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        out["mlx"] = f"unavailable: {e}"
    return out


def record_start(settings_path: Path, entry: dict) -> None:
    s = json.loads(settings_path.read_text())
    s["starts"].append(entry)
    settings_path.write_text(json.dumps(s, indent=1) + "\n")


# ---------------------------------------------------------------- servers

def rule7_ok() -> tuple[bool, str]:
    """Standing rule 7: Ollama's server must run with LLAMA_ARG_CACHE_RAM=0."""
    pid = subprocess.run(["lsof", "-nP", "-iTCP:11434", "-sTCP:LISTEN", "-t"], capture_output=True, text=True).stdout.split()
    if not pid:
        return False, "no Ollama server listening on 11434"
    env = subprocess.run(["ps", "eww", "-p", pid[0]], capture_output=True, text=True).stdout.replace(" ", "\n").split("\n")
    n = sum(1 for t in env if t == "LLAMA_ARG_CACHE_RAM=0")
    return n == 1, f"LLAMA_ARG_CACHE_RAM=0 count {n} on pid {pid[0]}"


def mlx_server_cmd(arm: str) -> list[str]:
    return [str(C.LAB_PY), "-m", "mlx_lm", "server", "--model", str(C.pack_dir(arm)), "--host", "127.0.0.1",
            "--port", str(C.MLX_PORT), "--prompt-cache-size", "0"]


def wait_ready(url: str, timeout: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(1)
    raise SystemExit(f"server at {url} not ready after {timeout:.0f} s")


def start_mlx(arm: str, log_path: Path) -> subprocess.Popen:
    if not C.pack_dir(arm).is_dir():
        raise SystemExit(f"refused: pack snapshot missing: {C.rel(C.pack_dir(arm))}")
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    f = log_path.open("a")
    p = subprocess.Popen(mlx_server_cmd(arm), stdout=f, stderr=subprocess.STDOUT, env=env)
    log(f"mlx_lm server pid {p.pid}: {' '.join(mlx_server_cmd(arm)).replace(str(C.HOME), '~')}")
    try:
        wait_ready(f"http://127.0.0.1:{C.MLX_PORT}/v1/models")
    except BaseException:
        stop_pid(p)
        raise
    return p


def stop_pid(p: subprocess.Popen | None, grace: float = 15) -> None:
    """Stop one process we started, by its number (standing rule 6)."""
    if p is None or p.poll() is not None:
        return
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def ollama_stop() -> None:
    subprocess.run(["ollama", "stop", C.OLLAMA_MODEL], capture_output=True, text=True, timeout=60)
    ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=30).stdout
    log("ollama stop llama31-kurt-q4_0; ollama ps:\n" + ps.strip())


# ---------------------------------------------------------------- lm_eval

def lm_eval_cmd(base_url: str, model: str, run_dir: Path, limit: int | None) -> list[str]:
    cmd = [str(C.LM_EVAL_PY), "-m", "lm_eval", "--model", "local-chat-completions",
           "--model_args", f"base_url={base_url},model={model},num_concurrent=1",
           "--tasks", "gsm8k", "--apply_chat_template", "--log_samples",
           "--output_path", str(run_dir / "out"), "--use_cache", str(run_dir / "cache" / "lm"),
           "--seed", C.SEED]
    if limit:
        cmd += ["--limit", str(limit)]
    return cmd


def lm_eval_env() -> dict:
    return dict(os.environ, HF_HOME=str(C.LM_EVAL_HF_HOME), HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false")


def stop_time(hhmm: str | None) -> dt.datetime | None:
    """HH:MM (or HH:MM:SS) local time, today or else tomorrow."""
    if not hhmm:
        return None
    parts = [int(x) for x in hhmm.split(":")]
    h, m, sec = (parts + [0])[:3]
    now = dt.datetime.now()
    t = now.replace(hour=h, minute=m, second=sec, microsecond=0)
    return t if t > now else t + dt.timedelta(days=1)


def newest(pattern: str, after: float) -> Path | None:
    files = [Path(p) for p in glob.glob(pattern, recursive=True) if os.path.getmtime(p) >= after]
    return max(files, key=os.path.getmtime) if files else None


def run(a) -> int:
    if not C.LM_EVAL_PY.exists():
        print(f"refused: lm_eval venv missing at {C.rel(C.LM_EVAL_PY)}")
        return 3
    base_url, model = (a.endpoint, a.model or "fake") if a.endpoint else C.arm_endpoint(a.arm)
    run_dir = Path(a.root) / f"{a.arm}-sit{a.sit}"
    try:
        settings_path = check_settings(run_dir, identity(a.arm, a.sit, base_url, model))
    except SystemExit as e:
        print(e)
        return 3
    server = None
    t_start = time.time()
    entry = {"start": dt.datetime.now().isoformat(timespec="seconds"), "limit": a.limit, "stop_at": a.stop_at,
             "versions": versions() if not a.endpoint else {"endpoint_override": True},
             "command": " ".join(lm_eval_cmd(base_url, model, run_dir, a.limit)).replace(str(C.HOME), "~")}
    rc = 5
    try:
        if not a.endpoint:
            if a.arm == "G":
                ok, why = rule7_ok()
                log(f"rule 7: {why}")
                if not ok:
                    print("refused: Ollama runs without LLAMA_ARG_CACHE_RAM=0 (standing rule 7)")
                    return 3
            else:
                server = start_mlx(a.arm, run_dir / "mlx-server.log")
                entry["server_pid"] = server.pid
                entry["server_command"] = " ".join(mlx_server_cmd(a.arm)).replace(str(C.HOME), "~")
        cmd = lm_eval_cmd(base_url, model, run_dir, a.limit)
        log("lm_eval: " + entry["command"])
        with (run_dir / "lm_eval.log").open("a") as lf:
            child = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=lm_eval_env(), cwd=str(run_dir))
            entry["lm_eval_pid"] = child.pid
            deadline = stop_time(a.stop_at)
            try:
                while child.poll() is None:
                    if deadline and dt.datetime.now() >= deadline:
                        log(f"--stop-at {a.stop_at}: stopping lm_eval pid {child.pid}")
                        stop_pid(child, grace=10)
                        entry["stopped_at"] = dt.datetime.now().isoformat(timespec="seconds")
                        rc = 4
                        break
                    time.sleep(0.5)
            except BaseException:  # SIGTERM or Ctrl-C on the runner: stop our child by its number, keep the cache
                stop_pid(child, grace=10)
                entry["stopped_at"] = dt.datetime.now().isoformat(timespec="seconds")
                raise
        if rc == 4:
            return 4
        if child.returncode != 0:
            log(f"lm_eval exit {child.returncode}; see {C.rel(run_dir / 'lm_eval.log')}")
            return 5
        res = newest(str(run_dir / "out" / "**" / "results_*.json"), t_start)
        smp = newest(str(run_dir / "out" / "**" / "samples_gsm8k_*.jsonl"), t_start)
        if not res or not smp:
            log("lm_eval wrote no results or samples file")
            return 5
        rows = C.rows_from_samples(smp)
        printed = C.lm_eval_scores(res)
        flex = sum(r["em_flexible"] for r in rows) / len(rows)
        strict = sum(r["em_strict"] for r in rows) / len(rows)
        entry.update({"results_file": C.rel(res), "samples_file": C.rel(smp), "questions": len(rows),
                      "flexible": flex, "strict": strict, "lm_eval_flexible": printed["flexible"],
                      "lm_eval_strict": printed["strict"]})
        if abs(flex - printed["flexible"]) > 1e-12 or abs(strict - printed["strict"]) > 1e-12:
            log(f"rows {flex:.6f}/{strict:.6f} != lm_eval {printed['flexible']:.6f}/{printed['strict']:.6f}")
            return 6
        out = (Path(a.rows_dir) / f"{a.arm}-sit{a.sit}.jsonl") if (not a.limit and len(rows) == C.N_QUESTIONS) \
            else run_dir / f"rows-limit{a.limit or len(rows)}.jsonl"
        C.write_rows(rows, out)
        entry["rows_file"] = C.rel(out)
        log(f"{a.arm} sit {a.sit}: {len(rows)} questions, flexible {100 * flex:.2f}%, strict {100 * strict:.2f}% "
            f"(= lm_eval's printed values) -> {C.rel(out)}")
        rc = 0
        return 0
    finally:
        stop_pid(server)
        if a.arm == "G" and not a.endpoint:
            ollama_stop()
        entry["end"] = dt.datetime.now().isoformat(timespec="seconds")
        entry["wall_s"] = round(time.time() - t_start, 1)
        entry["exit"] = rc
        record_start(settings_path, entry)


# ---------------------------------------------------------------- smoke

def smoke(a) -> int:
    doc_file = C.PROBES / f"smoke-doc{a.doc}.json"
    d = json.loads(doc_file.read_text())
    base_url, model = (a.endpoint, a.model or "fake") if a.endpoint else C.arm_endpoint(a.arm)
    body = {"messages": d["messages"], "model": model, "max_tokens": 256, "temperature": 0.0, "stop": STOP,
            "seed": 1234}
    if a.raw:
        # the packs' rendered text, no template applied by the server: a prompt-text check beside the chat smoke
        text_in = d["rendered_without_bos"]
        if a.endpoint:
            pass
        elif a.arm == "G":
            base_url = f"{C.OLLAMA_URL}/api/generate"
            body = {"model": model, "prompt": text_in, "raw": True, "stream": False,
                    "options": {"temperature": 0, "seed": 1234, "num_predict": 256, "stop": STOP}}
        else:
            base_url = f"http://127.0.0.1:{C.MLX_PORT}/v1/completions"
            body = {"model": model, "prompt": text_in, "max_tokens": 256, "temperature": 0.0, "stop": STOP,
                    "seed": 1234}
    server = None
    try:
        if not a.endpoint:
            if a.arm == "G":
                ok, why = rule7_ok()
                log(f"rule 7: {why}")
                if not ok:
                    print("refused: Ollama runs without LLAMA_ARG_CACHE_RAM=0 (standing rule 7)")
                    return 3
                ollama_stop()  # a fresh load for this call
            else:
                Path(a.root, "smoke").mkdir(parents=True, exist_ok=True)
                server = start_mlx(a.arm, Path(a.root) / "smoke" / f"{a.arm}-server.log")
        t0 = time.time()
        req = urllib.request.Request(base_url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            resp = json.loads(r.read())
        wall = time.time() - t0
    finally:
        stop_pid(server)
        if a.arm == "G" and not a.endpoint:
            ollama_stop()
    if "response" in resp:  # Ollama /api/generate
        text = resp["response"]
        usage = {"prompt_tokens": resp.get("prompt_eval_count"), "completion_tokens": resp.get("eval_count")}
        finish = resp.get("done_reason")
    else:
        ch = resp["choices"][0]
        text = ch["message"]["content"] if "message" in ch else ch.get("text", "")
        usage = resp.get("usage", {})
        finish = ch.get("finish_reason")
    line = {"time": dt.datetime.now().isoformat(timespec="seconds"), "arm": a.arm, "mode": "raw" if a.raw else "chat",
            "doc_id": a.doc,
            "messages_sha256": C.messages_sha(d["messages"]), "prompt_tokens": usage.get("prompt_tokens"),
            "expected_prompt_tokens": d["prompt_tokens_packs"], "completion_tokens": usage.get("completion_tokens"),
            "answer_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "wall_s": round(wall, 2),
            "finish_reason": finish}
    out = Path(a.root) / "smoke" / f"{a.arm}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(line) + "\n")
    print(json.dumps(line))
    if line["prompt_tokens"] != line["expected_prompt_tokens"]:
        print(f"NOTE: prompt_tokens {line['prompt_tokens']} != expected {line['expected_prompt_tokens']}")
    return 0


def _sigterm(signum, frame):
    raise SystemExit(143)


def main(argv=None) -> int:
    signal.signal(signal.SIGTERM, _sigterm)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "smoke"):
        p = sub.add_parser(name)
        p.add_argument("--arm", choices=C.ARMS, required=True)
        p.add_argument("--root", default=str(C.RUN_ROOT))
        p.add_argument("--endpoint", help="tests only: another /v1/chat/completions URL (no server is started)")
        p.add_argument("--model", help="tests only: the model name sent with --endpoint")
        if name == "run":
            p.add_argument("--sit", type=int, required=True)
            p.add_argument("--limit", type=int)
            p.add_argument("--stop-at", help="HH:MM[:SS] local time: stop the lm_eval child; the cache keeps the answers so far")
            p.add_argument("--rows-dir", default=str(C.ROWS_DIR))
        else:
            p.add_argument("--doc", type=int, default=0)
            p.add_argument("--raw", action="store_true",
                           help="send the packs' rendered text instead of messages (G: /api/generate raw; MLX: /v1/completions)")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else smoke(a)


if __name__ == "__main__":
    sys.exit(main())

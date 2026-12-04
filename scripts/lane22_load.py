"""Lane 22 (vllm-metal): the load arm. The 20 email-triage held-out requests, closed loop, at concurrency 1, 2, 4 and 8,
three rounds each, against one local server; one JSON line per request to docs/probes/vllm-metal/load.jsonl.

  HF_HUB_OFFLINE=1 python3 scripts/lane22_load.py vllm   # arm L
  HF_HUB_OFFLINE=1 python3 scripts/lane22_load.py mlx    # arm L-mlx (mlx_lm.server)

Definitions are the ones the prediction fixed (predictions/vllm-metal.md, note of 4 Dec):
- closed loop: c worker threads take the next case from the round's queue of 20 until it is empty;
- each request: wilco's first request for that case, byte for byte (.lab-scratch/lane22-requests.jsonl, written by scripts/lane22_capture.py; hashes in requests-index.jsonl), temperature 0,
  the agent's max_tokens, streamed with stream_options.include_usage so completion tokens come from the server;
- before each level, one warm-up request (round -1), never counted;
- per request: client-side seconds to the first chunk carrying text (thinking included) and to the last byte, tokens,
  finish reason, and sha256 of the raw text and of the answer after the lab's thinking split.
One server process per arm, started and stopped (by process group) here. An arm already in the file is refused.
"""
import hashlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lane22_server as S  # noqa: E402

MODEL = "mlx-community/gemma-4-e2b-it-4bit"
LEVELS = (1, 2, 4, 8)
ROUNDS = 3
OUT = ROOT / "docs/probes/vllm-metal/load.jsonl"
REQ = ROOT / ".lab-scratch/lane22-requests.jsonl"      # scripts/lane22_capture.py; index committed
ARMS = {"vllm": ("L", 8000), "mlx": ("L-mlx", 8080)}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def tokenizer():
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer
    return load_tokenizer(Path(snapshot_download(MODEL, local_files_only=True)))


def one(base_url, kind, req, tk):
    from lab.metering import split_thinking
    body = {"model": MODEL, "messages": req["messages"], "temperature": 0.0, "max_tokens": req["max_tokens"],
            "stream": True, "stream_options": {"include_usage": True}}
    if kind == "vllm":
        body["skip_special_tokens"] = False                # as S1: the thought markers reach the client
    t0 = time.perf_counter()
    ttft, parts, reasoning_parts, usage, finish = None, [], [], None, None
    # connect-only retry: mlx_lm.server is a ThreadingHTTPServer (listen backlog 5), which refused a connection at
    # c=8 on attempt 1 (docs/probes/vllm-metal/lmlx-attempt1.txt). A refused connect is retried after 50 ms and
    # counted; the latency clock keeps running from the first attempt, so the wait is inside e2e and TTFT.
    retries = 0
    while True:
        try:
            r = requests.post(base_url + "/chat/completions", json=body, stream=True, timeout=1800)
            break
        except requests.exceptions.ConnectionError:
            retries += 1
            if retries > 200:
                raise
            time.sleep(0.05)
    with r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                txt = d.get("content") or ""
                rtxt = d.get("reasoning") or d.get("reasoning_content") or ""
                if (txt or rtxt) and ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(txt); reasoning_parts.append(rtxt)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    e2e = time.perf_counter() - t0
    raw = "".join(parts)
    if kind == "vllm" and tk.has_thinking:
        content, reasoning = split_thinking(raw, tk.think_start, tk.think_end, False)
    else:                                                  # mlx_lm.server splits on its side (content vs reasoning)
        content, reasoning = raw, "".join(reasoning_parts)
    return {"ttft_s": ttft, "e2e_s": e2e, "connect_retries": retries, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": (usage or {}).get("completion_tokens"), "finish_reason": finish,
            "raw_sha256": sha(raw + "\x00" + "".join(reasoning_parts)), "content_sha256": sha(content),
            "content_chars": len(content), "reasoning_chars": len(reasoning)}


def run_round(base_url, kind, reqs, c, arm, level, rnd, tk, out_rows):
    q = queue.Queue()
    for r in reqs:
        q.put(r)
    lock = threading.Lock()
    t_round = time.perf_counter()
    errors = []

    def worker(w):
        while True:
            try:
                r = q.get_nowait()
            except queue.Empty:
                return
            t_send = time.perf_counter() - t_round
            try:
                res = one(base_url, kind, r, tk)
            except Exception as exc:
                errors.append(f"{r['case']}: {type(exc).__name__}: {exc}")
                return
            with lock:
                out_rows.append({"arm": arm, "model": MODEL, "level": level, "round": rnd, "case": r["case"],
                                 "worker": w, "t_send_s": t_send, "t_done_s": time.perf_counter() - t_round, **res})

    ts = [threading.Thread(target=worker, args=(w,)) for w in range(c)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errors:
        raise SystemExit(f"{arm} c={level} round {rnd}: {errors[:3]}")
    return time.perf_counter() - t_round


def main():
    kind = sys.argv[1]
    arm, port = ARMS[kind]
    os.environ["HF_HUB_OFFLINE"] = "1"
    if OUT.exists() and any(json.loads(x).get("arm") == arm for x in OUT.read_text().splitlines() if x.strip()):
        sys.exit(f"refused: arm {arm} already in {OUT.name}; load rows are never regenerated")
    reqs = [json.loads(x) for x in REQ.read_text().splitlines() if x.strip()]
    reqs = [r for r in reqs if r["exam"] == "email-triage" and r["split"] == "heldout"]
    assert len(reqs) == 20, len(reqs)
    tk = tokenizer()
    log = ROOT / "docs/probes/vllm-metal" / f"server-load-{arm}.log"
    srv = S.Server(kind, MODEL, port, log)
    rows, rounds = [], []
    srv.start()
    try:
        for c in LEVELS:
            warm = []
            run_round(srv.base_url, kind, reqs[:1], 1, arm, c, -1, tk, warm)
            rows += warm
            for rnd in range(ROUNDS):
                if srv.swap_stopped:
                    raise SystemExit("swap stop fired; arm stopped")
                wall = run_round(srv.base_url, kind, reqs, c, arm, c, rnd, tk, rows)
                got = [x for x in rows if x["level"] == c and x["round"] == rnd]
                rounds.append({"arm": arm, "level": c, "round": rnd, "wall_s": wall, "n": len(got)})
                tok = sum(x["completion_tokens"] for x in got)
                print(f"{arm} c={c} round {rnd}: {len(got)} req, {tok} tok, {wall:.1f} s, {tok / wall:.1f} tok/s",
                      file=sys.stderr, flush=True)
    finally:
        meta = srv.stop()
    meta["cmd"] = [Path(meta["cmd"][0]).name, *meta["cmd"][1:]]
    with open(OUT, "a") as fh:
        fh.write(json.dumps({"_meta": {"arm": arm, "server": meta, "levels": LEVELS, "rounds": ROUNDS,
                                       "server_log": str(log.relative_to(ROOT))}}) + "\n")
        for r in rounds:
            fh.write(json.dumps({"_round": r}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{arm}: {len(rows)} rows -> {OUT.relative_to(ROOT)}; server {json.dumps(meta)}")


if __name__ == "__main__":
    main()

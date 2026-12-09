"""Lane 07 (rented box): drive the Modal endpoint from the laptop. The lab env (wilco imports, requests, mlx tokenizer).

  E="HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> LANE07_URL_FP8=... LANE07_URL_BF16=... LANE07_TOKEN_FILE=<wk.ws file>"
  env $E $P scripts/lane07_drive.py cold  fp8        # cold start: first /health 200 from a scaled-to-zero app; RTT
  env $E $P scripts/lane07_drive.py gate  fp8        # /tokenize all 83 captured requests vs the laptop tokenizer
  env $E $P scripts/lane07_drive.py warm  fp8        # warm-up requests, never counted
  env $E $P scripts/lane07_drive.py sit   fp8        # 83 cases once, graded by wilco -> results/rented-box-fp8.json
  env $E $P scripts/lane07_drive.py bracket fp8 ctrl1   # 6 samples of the fixed bracket request (protocol rule 2)
  env $E $P scripts/lane07_drive.py load  fp8        # the Superfluid arm: c = 1, 2, 4, 8, 1 on 8 email-triage held-out

Every step appends its UTC interval to docs/probes/rented-box/ledger.jsonl, the client-side spend tally (container-hours x
the day's rate, protocol of the modal rules: stop at 80% of the $5 cap). A step refuses when the tally plus its own
estimate passes $4.00. Nothing secret is written: the endpoint URL and the proxy token stay in the environment.

Request path of `sit`: scripts/lane22_sit.ServerAdapter (wilco's own ChatCompletionsAdapter, the lab's thinking split,
per-call meter), with base_url = the Modal endpoint and the proxy token as wilco's bearer api_key. Counts of tokens are
the server's usage block (the model's own tokenizer), never streamed chunks.
"""
import hashlib
import json
import os
import platform
import queue
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)
from lab import cases as C, results  # noqa: E402
from lab.cli import _prediction_committed  # noqa: E402

PRED = "rented-box"
PROBE = ROOT / "docs/probes/rented-box"
LEDGER = PROBE / "ledger.jsonl"
REQ = ROOT / ".lab-scratch/lane22-requests.jsonl"         # scripts/lane22_capture.py (index committed, --check)
SERVED = "gemma-4-e4b-it"
HF_REF = "google/gemma-4-E4B-it"
HF_REV = "fee6332c1abaafb77f6f9624236c63aa2f1d0187"
LAPTOP_TOKENIZER = "mlx-community/gemma-4-e4b-it-8bit"   # tokenizer.json and chat_template.jinja byte-identical (sha256)
RATE_USD_H = 0.74 + 4 * 0.0473 + 16 * 0.008               # L4 + 4 cores + 16 GiB, docs/probes/rented-box/billing-rates-*
STOP_USD = 4.00
BRACKET_CASE = ("recap", "long-day-train-3")
LOAD_LEVELS = (1, 2, 4, 8, 1)                              # c = 1 control before and after (rule 2)
LOAD_ROUNDS = 6
VLLM_DESC = "vllm 0.34.0 (CUDA) on Modal, 1x Nvidia L4, cpu=4, memory=16 GiB, @modal.web_server + proxy auth"


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def url(arm):
    u = os.environ[f"LANE07_URL_{arm.upper()}"].rstrip("/")
    return u


def token():
    return Path(os.environ["LANE07_TOKEN_FILE"]).read_text().strip()


def hdr():
    return {"Authorization": f"Bearer {token()}", "Content-Type": "application/json"}


def tally():
    """Container-seconds so far x rate, from the ledger's `up` / `down` events (a server session runs from the first
    request to a scaled-to-zero app until the lane has seen its container stopped; an open session counts to now).
    Conservative: idle time inside a session is counted, because the container bills while it waits."""
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()] if LEDGER.exists() else []
    secs, open_at = 0.0, None
    for r in rows:
        if r.get("event") == "up" and open_at is None:
            open_at = r["epoch"]
        elif r.get("event") == "down" and open_at is not None:
            secs += r["epoch"] - open_at; open_at = None
    if open_at is not None:
        secs += time.time() - open_at
    return secs / 3600 * RATE_USD_H, secs


def event(kind, arm):
    PROBE.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps({"event": kind, "arm": arm, "utc": now(), "epoch": round(time.time(), 1)}) + "\n")


def ledger(step, arm, t0_utc, seconds, **kw):
    PROBE.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps({"step": step, "arm": arm, "start_utc": t0_utc, "end_utc": now(),
                             "seconds": round(seconds, 1), "rate_usd_h": RATE_USD_H, **kw}) + "\n")
    usd, s = tally()
    print(f"[tally] {s / 3600:.3f} container-h -> ${usd:.3f} of the ${STOP_USD:.2f} stop", file=sys.stderr, flush=True)


def guard(est_s):
    usd, _ = tally()
    proj = usd + est_s / 3600 * RATE_USD_H
    if proj > STOP_USD:
        sys.exit(f"refused: tally ${usd:.2f} + this step's estimate ${est_s / 3600 * RATE_USD_H:.2f} passes "
                 f"the ${STOP_USD:.2f} stop (80% of the $5 cap)")


def laptop_tokenizer():
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer
    return load_tokenizer(Path(snapshot_download(LAPTOP_TOKENIZER, local_files_only=True)))


def captured():
    return [json.loads(x) for x in REQ.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------- cold start, RTT
def cmd_cold(arm):
    guard(900)
    event("up", arm)
    t0u, t0 = now(), time.perf_counter()
    first_status, polls = None, 0
    while True:
        polls += 1
        try:
            r = requests.get(url(arm) + "/health", headers=hdr(), timeout=150)
            first_status = first_status or r.status_code
            if r.status_code == 200:
                break
        except requests.RequestException as exc:
            first_status = first_status or type(exc).__name__
        if time.perf_counter() - t0 > 600:
            ledger("cold", arm, t0u, time.perf_counter() - t0)
            sys.exit("cold start: no /health 200 in 600 s")
        time.sleep(2)
    cold = time.perf_counter() - t0
    rtt = []
    for _ in range(11):
        t = time.perf_counter(); requests.get(url(arm) + "/health", headers=hdr(), timeout=30); rtt.append(time.perf_counter() - t)
    rtt.sort()
    noauth = requests.get(url(arm) + "/health", timeout=30).status_code
    row = {"arm": arm, "start_utc": t0u, "cold_start_s": round(cold, 1), "polls": polls,
           "rtt_health_s": [round(x, 3) for x in rtt], "rtt_median_s": round(rtt[5], 3),
           "status_without_token": noauth,
           "definition": "client clock from the first /health request to a scaled-to-zero app until the first 200; "
                         "includes container start, the bandwidth probe (its own seconds in the probe file), "
                         "weight load from the Volume and vLLM's compile/graph capture"}
    with open(PROBE / "cold.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    ledger("cold", arm, t0u, cold)
    print(json.dumps(row))


# ---------------------------------------------------------------- gate: prompt identity
def cmd_gate(arm):
    guard(600)
    t0u, t0 = now(), time.perf_counter()
    tk = laptop_tokenizer()
    rows = []
    for r in captured():
        body = {"model": SERVED, "messages": r["messages"], "add_generation_prompt": True}
        v = requests.post(url(arm) + "/tokenize", headers=hdr(), json=body, timeout=120)
        v.raise_for_status()
        v = v.json()["tokens"]
        a = tk.apply_chat_template(r["messages"], add_generation_prompt=True)
        h = lambda ids: hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()
        rows.append({"exam": r["exam"], "case": r["case"], "lab_n": len(a), "vllm_n": len(v),
                     "lab_sha256": h(a), "vllm_sha256": h(v)})
    same = [r for r in rows if r["lab_sha256"] == r["vllm_sha256"]]
    summ = {"requests": len(rows), "identical": len(same),
            "differ": [f"{r['exam']}/{r['case']}" for r in rows if r not in same]}
    out = PROBE / f"prompt-ids-{arm}.json"
    out.write_text(json.dumps({"arm": arm, "laptop_tokenizer": LAPTOP_TOKENIZER, "rows": rows, "summary": summ},
                              indent=1) + "\n")
    ledger("gate", arm, t0u, time.perf_counter() - t0)
    print(json.dumps(summ))
    return 0 if not summ["differ"] else 1


# ---------------------------------------------------------------- one streamed request (bracket, warm-up, load)
def one(arm, req, tk, max_tokens=None):
    from lab.metering import split_thinking
    body = {"model": SERVED, "messages": req["messages"], "temperature": 0.0,
            "max_tokens": max_tokens or req["max_tokens"], "stream": True,
            "stream_options": {"include_usage": True}, "skip_special_tokens": False}
    t0 = time.perf_counter()
    ttft, parts, usage, finish = None, [], None, None
    with requests.post(url(arm) + "/v1/chat/completions", headers=hdr(), json=body, stream=True, timeout=600) as r:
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
                txt = (ch.get("delta") or {}).get("content") or ""
                if txt and ttft is None:
                    ttft = time.perf_counter() - t0
                parts.append(txt)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    e2e = time.perf_counter() - t0
    raw = "".join(parts)
    content, reasoning = split_thinking(raw, tk.think_start, tk.think_end, False) if tk.has_thinking else (raw, "")
    ct = (usage or {}).get("completion_tokens")
    return {"ttft_s": ttft, "e2e_s": e2e, "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "completion_tokens": ct, "finish_reason": finish,
            "decode_tps": (ct - 1) / (e2e - ttft) if ct and ttft and e2e > ttft else None,
            "raw_sha256": sha(raw), "content_sha256": sha(content), "content_chars": len(content),
            "reasoning_chars": len(reasoning)}


def bracket_req():
    e, c = BRACKET_CASE
    return next(r for r in captured() if r["exam"] == e and r["case"] == c)


def cmd_warm(arm):
    guard(300)
    t0u, t0 = now(), time.perf_counter()
    tk = laptop_tokenizer()
    req = bracket_req()
    got = [one(arm, req, tk, max_tokens=64) for _ in range(3)]
    with open(PROBE / "warmup.jsonl", "a") as fh:
        for i, g in enumerate(got):
            fh.write(json.dumps({"arm": arm, "i": i, "utc": t0u, "max_tokens": 64, **g}) + "\n")
    ledger("warm", arm, t0u, time.perf_counter() - t0)
    print([round(g["e2e_s"], 2) for g in got])


def cmd_bracket(arm, tag):
    guard(900 if arm == "bf16" else 450)
    t0u, t0 = now(), time.perf_counter()
    tk = laptop_tokenizer()
    req = bracket_req()
    one(arm, req, tk, max_tokens=16)                       # not counted: first request after a possible idle gap
    with open(PROBE / "bracket.jsonl", "a") as fh:
        for i in range(6):
            g = one(arm, req, tk)
            fh.write(json.dumps({"arm": arm, "tag": tag, "sample": i, "case": "/".join(BRACKET_CASE),
                                 "utc": now(), **g}) + "\n")
            print(f"bracket {arm} {tag} {i}: {g['completion_tokens']} tok, decode {g['decode_tps']:.2f} tok/s, "
                  f"e2e {g['e2e_s']:.1f} s", file=sys.stderr, flush=True)
    ledger("bracket-" + tag, arm, t0u, time.perf_counter() - t0)


# ---------------------------------------------------------------- the Superfluid arm (load)
def cmd_load(arm):
    guard(1800)
    t0u, t0 = now(), time.perf_counter()
    tk = laptop_tokenizer()
    reqs = sorted((r for r in captured() if r["exam"] == "email-triage" and r["split"] == "heldout"),
                  key=lambda r: r["case"])[:8]
    out = PROBE / "load.jsonl"
    rows, rounds = [], []
    for li, c in enumerate(LOAD_LEVELS):
        for rnd in range(LOAD_ROUNDS):
            q = queue.Queue()
            for r in reqs:
                q.put(r)
            lock, errors, t_round = threading.Lock(), [], time.perf_counter()

            def worker(w):
                while True:
                    try:
                        r = q.get_nowait()
                    except queue.Empty:
                        return
                    ts = time.perf_counter() - t_round
                    try:
                        g = one(arm, r, tk)
                    except Exception as exc:
                        errors.append(f"{r['case']}: {type(exc).__name__}: {exc}")
                        return
                    with lock:
                        rows.append({"arm": arm, "phase": li, "level": c, "round": rnd, "case": r["case"], "worker": w,
                                     "t_send_s": ts, "t_done_s": time.perf_counter() - t_round, **g})

            th = [threading.Thread(target=worker, args=(w,)) for w in range(c)]
            [t.start() for t in th]; [t.join() for t in th]
            wall = time.perf_counter() - t_round
            if errors:
                ledger("load", arm, t0u, time.perf_counter() - t0)
                sys.exit(f"load c={c} round {rnd}: {errors[:3]}")
            got = [x for x in rows if x["phase"] == li and x["round"] == rnd]
            tok = sum(x["completion_tokens"] for x in got)
            rounds.append({"phase": li, "level": c, "round": rnd, "wall_s": wall, "n": len(got), "tokens": tok})
            print(f"load c={c} (phase {li}) round {rnd}: {tok} tok, {wall:.1f} s, {tok / wall:.1f} tok/s",
                  file=sys.stderr, flush=True)
    with open(out, "a") as fh:
        fh.write(json.dumps({"_meta": {"arm": arm, "levels": LOAD_LEVELS, "rounds": LOAD_ROUNDS,
                                       "cases": [r["case"] for r in reqs], "start_utc": t0u}}) + "\n")
        for r in rounds:
            fh.write(json.dumps({"_round": r}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    ledger("load", arm, t0u, time.perf_counter() - t0)


# ---------------------------------------------------------------- the exam sitting
def cmd_sit(arm):
    from lab.run import _git, _sysctl, import_wilco_runner
    from lane22_sit import ServerAdapter, full_plan
    name = f"rented-box-{arm}"
    out = ROOT / "results" / f"{name}.json"
    if out.exists():
        sys.exit(f"refused: {out} exists; results are never overwritten")
    ok, why, commit = _prediction_committed(PRED)
    if not ok:
        sys.exit(f"refused: {why}")
    problems = C.verify_pin()
    if problems:
        sys.exit("refused: wilco pin does not hold:\n  " + "\n  ".join(problems))
    guard(3000 if arm == "fp8" else 4200)
    runner, router = import_wilco_runner()
    tk = laptop_tokenizer()
    adapter = ServerAdapter(router, url(arm) + "/v1", tk)
    adapter.inner.api_key = token()                        # wilco sends it as `Authorization: Bearer`; Modal's proxy auth
    plan = full_plan()
    rows = []
    t0u, t0 = now(), time.perf_counter()
    real = runner.adapter_for
    runner.adapter_for = lambda *a, **k: adapter
    try:
        for exam, ids in plan:
            agent = runner.load_agent(exam)
            doc = json.loads(C.cases_path(exam).read_text())
            by_id = {c["id"]: c for c in doc["cases"]}
            for cid in ids:
                usd, _ = tally()
                if usd + (time.perf_counter() - t0) / 3600 * RATE_USD_H > STOP_USD:
                    raise SystemExit("spend stop: the tally reached $4.00 during the sitting")
                n0 = len(adapter.calls)
                start = now(); c0 = time.perf_counter()
                res = runner.run_exam(agent, {**doc, "cases": [by_id[cid]]}, provider="mlx", model=SERVED)
                wall = time.perf_counter() - c0
                g = res["cases"][0]
                row = {"exam": exam, "case": cid, "split": g["split"], "load": 0, "passed": bool(g["passed"]),
                       "failed_checks": g.get("failed_checks", []),
                       **({"wilco_error": str(g["got"]["error"])[:300]}
                          if isinstance(g.get("got"), dict) and "error" in g["got"] else {}),
                       "start_utc": start, "end_utc": now(), "wall_s": wall, "calls": adapter.calls[n0:]}
                rows.append(row)
                print(f"{arm} {exam}/{cid}: {'PASS' if row['passed'] else 'FAIL'} {wall:.1f}s "
                      f"{len(row['calls'])} call(s)", file=sys.stderr, flush=True)
    finally:
        runner.adapter_for = real
        ledger("sit", arm, t0u, time.perf_counter() - t0, n_rows=len(rows))
    agg = results.derive(rows)
    metric = "heldout_majority_pass_rate"
    doc = {
        "schema": results.SCHEMA, "run": name, "posted": True,
        "prediction": f"predictions/{PRED}.md", "prediction_commit": commit,
        "lab_commit": _git("rev-parse", "HEAD"),
        "model": {"ref": HF_REF, "snapshot": HF_REV, "served_by": VLLM_DESC,
                  "quantization": "fp8 (vLLM online W8A8, --quantization fp8)" if arm == "fp8" else "none (bf16)",
                  "nearest_build_of": "mlx-community/gemma-4-e4b-it-8bit (results/champion-e4b-8bit.json)",
                  "server_cmd": "scripts/lane07_modal.py serve_cmd('%s')" % arm,
                  "loads": [{"load": 0, "n_rows": len(rows)}],
                  "load_protocol": "one warm container for the whole sitting (warm-up requests sent first, "
                                   "docs/probes/rented-box/warmup.jsonl); requests one at a time (concurrency 1)",
                  "per_call_meter": "usage block of each response (prompt_tokens, completion_tokens); wall_s = "
                                    "client-side HTTP round trip laptop -> Modal endpoint, network included; "
                                    "gen_tps/prompt_tps/peak_memory_gb are not measured on this path (None, never 0)"},
        "wilco": {"dir": "<pin clone>", "pin": C.WILCO_PIN,
                  "cases_sha256": {e: C.EXAMS[e]["sha256"] for e, _ in plan},
                  "grader": "sandbox/runner.py run_exam (per case), adapter_for -> scripts/lane22_sit.ServerAdapter "
                            "around router.ChatCompletionsAdapter(base_url=Modal endpoint, api_key=proxy token, "
                            "extra_body skip_special_tokens false); content/reasoning split by "
                            "lab.metering.split_thinking",
                  "snapshot_rule": "one sitting: majority of one = the verdict",
                  "agents": {e: {k: runner.load_agent(e).get(k) for k in ("temperature", "max_tokens")}
                             for e, _ in plan}},
        "machine": {"client": _sysctl("hw.model"), "macos": platform.mac_ver()[0], "python": platform.python_version(),
                    "server": "Modal, Nvidia L4 (docs/probes/rented-box/probe-*.json)"},
        "exams": [e for e, _ in plan], "plan": plan,
        "metric": metric, "headline": agg[metric], "aggregates": agg,
        "energy": None, "energy_note": "rented card: no package meter; Wh not metered",
        "rows": rows, "rows_sha256": results.digest(rows),
    }
    out.write_text(json.dumps(doc, indent=1) + "\n")
    ok, msg = results.check(str(out))
    print(msg)
    return 0 if ok else 1


def main():
    step, arm = sys.argv[1], sys.argv[2]
    assert arm in ("fp8", "bf16"), arm
    os.environ["HF_HUB_OFFLINE"] = "1"
    if step == "down":                                    # after `modal container stop` showed none left
        event("down", arm); usd, secs = tally()
        print(f"[tally] session closed: {secs / 3600:.3f} container-h -> ${usd:.3f}"); return 0
    fn = {"cold": cmd_cold, "gate": cmd_gate, "warm": cmd_warm, "sit": cmd_sit, "load": cmd_load}.get(step)
    if step == "bracket":
        return cmd_bracket(arm, sys.argv[3])
    return fn(arm) or 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Lane 22 (vllm-metal): one sitting of the exams through the vLLM server (S1) or plain mlx-lm in the lane venv (C).

  # S1: the lab env (wilco imports, requests); starts and stops the vllm server itself
  HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> python3 scripts/lane22_sit.py s1 [--gate]
  # C: the lane venv (mlx 0.32.4, mlx-lm 4cfc647); lab.run.run_loads with one load, its `lab sit` child is the venv's
  HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> ~/.venvs/lab-inf-22/bin/python scripts/lane22_sit.py c [--gate]

--gate sits the one train case (email-triage/client-quote-request); without it, all 83 cases once (load 0).
Results: results/vllm-metal[-gate]-<arm>-<model short>.json, never overwritten; the prediction is predictions/vllm-metal.md.

S1 request path: wilco's own `router.ChatCompletionsAdapter` (the class `get_adapter` builds for any /chat/completions
endpoint) with base_url = the local server and extra_body {"skip_special_tokens": false}, so Gemma's thought markers
reach the client. While a call runs, `requests.post` is wrapped (as lab/hosted.py does): the wrapper times the call,
applies lab/metering.py's `split_thinking` to message.content with the tokenizer's own markers (the in-process
adapter's rule, LESSONS "dense-baselines" second lesson) and hands wilco the split body: content = the answer,
reasoning = the thought. wilco then parses, re-asks and grades exactly as it does for any provider. Neither wilco's
router.py nor lab/ is edited.
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)
from lab import cases as C, results  # noqa: E402
from lab.cli import _prediction_committed  # noqa: E402

PRED = "vllm-metal"
MODELS = {"a": "mlx-community/gemma-4-e2b-it-4bit", "b": "mlx-community/gemma-4-e4b-it-8bit"}
# explicit KV pool (--kv-cache-memory-bytes): A 2 GiB; B 1 GiB, so text weights 7.93 GB (safetensors header, vision
# and audio towers not loaded in text-only mode) + 1.07 GB pool + workspace stay under the 11.45 GB working set
KV_BYTES = {"a": 2 * 1024 ** 3, "b": 1024 ** 3}
GATE_PLAN = [["email-triage", ["client-quote-request"]]]
SCRATCH = ROOT / ".lab-scratch"


def full_plan():
    return [[e, [x["id"] for x in json.loads(C.cases_path(e).read_text())["cases"]]] for e in sorted(C.EXAMS)]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


class ServerAdapter:
    """wilco's ChatCompletionsAdapter, metered per call, with the lab's thinking split applied to each response."""

    def __init__(self, router, base_url, tokenizer):
        from lab.metering import split_thinking
        self.router, self.split = router, split_thinking
        self.inner = router.ChatCompletionsAdapter(base_url, extra_body={"skip_special_tokens": False})
        self.tk = tokenizer
        self.calls = []

    def _starts_in(self, messages):
        tk = self.tk
        if not tk.has_thinking:
            return False
        ptxt = tk.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return ptxt.rfind(tk.think_start) > ptxt.rfind(tk.think_end)

    def generate(self, messages, model, temperature=0.0, max_tokens=512):
        req = self.router.requests
        real_post = req.post
        tk = self.tk
        starts_in = self._starts_in(messages)
        seen = []

        def post(*a, **k):
            t0 = time.perf_counter()
            resp = real_post(*a, **k)
            wall = time.perf_counter() - t0
            body = resp.json() if resp.status_code == 200 else None
            if not isinstance(body, dict):
                seen.append({"http_status": resp.status_code, "wall_s": wall, "error": resp.text[:300]})
                return resp
            choice = body["choices"][0]
            msg = choice["message"]
            raw = msg.get("content") or ""
            content, reasoning = self.split(raw, tk.think_start if tk.has_thinking else None,
                                            tk.think_end if tk.has_thinking else None, starts_in)
            msg["content"], msg["reasoning"] = content, reasoning
            msg.pop("reasoning_content", None)
            resp._content = json.dumps(body).encode()          # wilco parses the split body, nothing else changes
            u = body.get("usage") or {}
            seen.append({"prompt_tokens": u.get("prompt_tokens"), "prompt_tps": None,
                         "gen_tokens": u.get("completion_tokens"), "gen_tps": None, "peak_memory_gb": None,
                         "finish_reason": choice.get("finish_reason"), "wall_s": wall,
                         "content_chars": len(content), "reasoning_chars": len(reasoning),
                         "raw_sha256": sha(raw), "content_sha256": sha(content)})
            return resp

        req.post = post
        try:
            return self.inner.generate(messages, model, temperature=temperature, max_tokens=max_tokens)
        finally:
            req.post = real_post
            self.calls.extend(seen)


def sit_s1(model, plan, name, out, posted, kv_bytes):
    from lab.run import _git, _now, _sysctl, import_wilco_runner, resolve_model
    from mlx_lm.utils import load_tokenizer
    import lane22_server as S
    runner, router = import_wilco_runner()
    path, snapshot = resolve_model(model)
    tk = load_tokenizer(Path(path))
    log = ROOT / "docs/probes/vllm-metal" / f"server-{name}.log"
    srv = S.Server("vllm", model, 8000, log, kv_bytes=kv_bytes)
    rows, meta = [], None
    srv.start()
    try:
        adapter = ServerAdapter(router, srv.base_url, tk)
        real = runner.adapter_for
        runner.adapter_for = lambda *a, **k: adapter
        try:
            for exam, ids in plan:
                agent = runner.load_agent(exam)
                doc = json.loads(C.cases_path(exam).read_text())
                by_id = {c["id"]: c for c in doc["cases"]}
                for cid in ids:
                    if srv.swap_stopped:
                        raise SystemExit("swap stop fired; arm stopped")
                    n0 = len(adapter.calls)
                    start = _now(); t0 = time.perf_counter()
                    res = runner.run_exam(agent, {**doc, "cases": [by_id[cid]]}, provider="mlx", model=model)
                    wall = time.perf_counter() - t0
                    g = res["cases"][0]
                    row = {"exam": exam, "case": cid, "split": g["split"], "load": 0, "passed": bool(g["passed"]),
                           "failed_checks": g.get("failed_checks", []),
                           **({"wilco_error": str(g["got"]["error"])[:300]}
                              if isinstance(g.get("got"), dict) and "error" in g["got"] else {}),
                           "start_utc": start, "end_utc": _now(), "wall_s": wall, "calls": adapter.calls[n0:]}
                    bad = [c for c in row["calls"] if "http_status" in c]
                    if bad:
                        raise SystemExit(f"{exam}/{cid}: HTTP failure from the server: {bad[0]}")
                    rows.append(row)
                    print(f"s1 {exam}/{cid}: {'PASS' if row['passed'] else 'FAIL'} {wall:.1f}s "
                          f"{len(row['calls'])} call(s)", file=sys.stderr, flush=True)
        finally:
            runner.adapter_for = real
    finally:
        meta = srv.stop()
    agg = results.derive(rows)
    metric = "heldout_majority_pass_rate"
    doc = {
        "schema": results.SCHEMA, "run": name, "posted": posted,
        "prediction": f"predictions/{PRED}.md", "prediction_commit": _prediction_committed(PRED)[2],
        "lab_commit": _git("rev-parse", "HEAD"),
        "model": {"ref": model, "snapshot": snapshot, "served_by": "vllm 0.34.0 + vllm-metal 0.34.0 (OpenAI server)",
                  "venv": "~/.venvs/lab-inf-22 (pip freeze: docs/probes/vllm-metal/env.txt)",
                  "mlx": "0.32.4", "mlx_lm": "git 4cfc6478473b0668ede3eb0cc93f2a9181a15052",
                  "server": {k: meta[k] for k in ("peak_group_rss_mb", "swap_growth_mb", "swap_stopped", "ready_s")},
                  "kv_cache_memory_bytes": kv_bytes,
                  "server_cmd": [Path(meta["cmd"][0]).name, *meta["cmd"][1:]],
                  "server_env": {"VLLM_METAL_MULTIMODAL_MODE": "text-only", "HF_HUB_OFFLINE": "1"},
                  "server_log": str(log.relative_to(ROOT)),
                  "loads": [{"load": 0, "n_rows": len(rows)}],
                  "load_protocol": "one server process for the whole sitting; requests one at a time (concurrency 1)",
                  "per_call_meter": "usage block of each response (prompt_tokens, completion_tokens); wall_s = "
                                    "client-side HTTP round trip; gen_tps/prompt_tps/peak_memory_gb are not "
                                    "measured on this path (None, never 0)"},
        "wilco": {"dir": "<pin clone>", "pin": C.WILCO_PIN,
                  "cases_sha256": {e: C.EXAMS[e]["sha256"] for e, _ in plan},
                  "grader": "sandbox/runner.py run_exam (per case), adapter_for -> scripts/lane22_sit.ServerAdapter "
                            "around router.ChatCompletionsAdapter(base_url=local vllm, extra_body skip_special_tokens "
                            "false); content/reasoning split by lab.metering.split_thinking",
                  "snapshot_rule": "one sitting: majority of one = the verdict",
                  "agents": {e: {k: runner.load_agent(e).get(k) for k in ("temperature", "max_tokens")}
                             for e, _ in plan}},
        "machine": {"model": _sysctl("hw.model"), "macos": platform.mac_ver()[0], "python": platform.python_version()},
        "exams": [e for e, _ in plan], "plan": plan,
        "metric": metric, "headline": agg[metric], "aggregates": agg,
        "energy": None, "energy_note": "no powermetrics capture in this run (needs the operator's sudo); Wh not metered",
        "rows": rows, "rows_sha256": results.digest(rows),
    }
    Path(out).write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def main():
    arm = sys.argv[1]
    gate = "--gate" in sys.argv
    mk = "b" if "--model-b" in sys.argv else "a"
    model = MODELS[mk]
    ok, why, commit = _prediction_committed(PRED)
    if not ok:
        sys.exit(f"refused: {why}")
    problems = C.verify_pin()
    if problems:
        sys.exit("refused: wilco pin does not hold:\n  " + "\n  ".join(problems))
    short = model.split("/")[-1]
    name = f"vllm-metal-{'gate-' if gate else ''}{arm}-{short}"
    out = ROOT / "results" / f"{name}.json"
    if out.exists():
        sys.exit(f"refused: {out} exists; results are never overwritten")
    plan = GATE_PLAN if gate else full_plan()
    if arm == "s1":
        sit_s1(model, plan, name, out, not gate, KV_BYTES[mk])
    elif arm == "c":
        import mlx.core as mx
        if mx.__version__ != "0.32.4":
            sys.exit(f"refused: arm C runs in the lane venv (mlx 0.32.4), this is mlx {mx.__version__}")
        from lab.run import run_loads
        run_loads(model, name, plan, 1, PRED, commit, out, SCRATCH, not gate)
    else:
        sys.exit(f"unknown arm {arm}")
    ok, msg = results.check(str(out))
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

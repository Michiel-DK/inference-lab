"""Lane 23 (ngram-spec): the lab's exams through lane 22's vLLM server path with vLLM's built-in n-gram speculation.

  HF_HUB_OFFLINE=1 LAB_WILCO_DIR=<pin clone> python3 scripts/lane23_sit.py <arm>

  arm   what                                                                       writes
  gate  ngram k=3, the one train case lane 22 gated on                             results/ngram-spec-gate-n-<m>.json
  n     ngram k=3, prompt-lookup 2..4, all 83 cases, concurrency 1                 results/ngram-spec-n-<m>.json
  n5    ngram k=5, prompt-lookup 2..4, all 83 cases                                results/ngram-spec-n5-<m>.json
  b0    bracket before N: 6 train cases, no speculation (lane 22's S1 server)      docs/probes/ngram-spec/bracket.jsonl
  b1    bracket after N5: the same 6 cases, no speculation                         docs/probes/ngram-spec/bracket.jsonl
  bs    POST-HOC, not pre-registered (added 10 Dec after N): the same 6 cases, no speculation, --no-async-scheduling
        (vllm-metal forces synchronous scheduling whenever speculation is on; S1 ran async; this separates the two)

Reuse, not copy: the sitting is lane 22's `lane22_sit.sit_s1` (wilco's ChatCompletionsAdapter around the local server,
the lab's thinking split, one call metered per HTTP round trip) and the server is lane 22's `lane22_server.Server`
(same command, 127.0.0.1, own session, stopped by process group, RSS and swap watcher). This script only
  - points `sit_s1` at this lane's prediction (predictions/ngram-spec.md) instead of lane 22's;
  - adds `--speculative-config` to the server command (the n-gram arms only) and moves the server to port 8023 and
    its log under docs/probes/ngram-spec/;
  - reads the server's Prometheus counters (/metrics: vllm:spec_decode_*) just before the server is stopped;
  - stamps the speculative config and those counters into the results file's `model` block (rows untouched).
Neither lane 22's scripts, lab/ nor wilco is edited. Results files are never overwritten.
"""
import json
import os
import re
import signal
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import lane22_server as S  # noqa: E402
import lane22_sit as L22  # noqa: E402
from lab import cases as C, results  # noqa: E402
from lab.cli import _prediction_committed  # noqa: E402

PRED = "ngram-spec"
MODEL = L22.MODELS["a"]
SHORT = MODEL.split("/")[-1]
PORT = 8023
PROBE = ROOT / "docs/probes/ngram-spec"
SCRATCH = ROOT / ".lab-scratch/lane23"
PGID_FILE = Path(os.environ.get("LANE23_PGID_FILE", "/tmp/lab-inf-23-ngram-spec/server.pgid"))
SPEC = {
    "n": {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_min": 2, "prompt_lookup_max": 4},
    "n5": {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_min": 2, "prompt_lookup_max": 4},
}
SPEC["gate"] = SPEC["n"]
# the bracket: the first two train cases of each exam (sorted ids), fixed before the run
BRACKET_PER_EXAM = 2


def bracket_plan():
    plan = []
    for e in sorted(C.EXAMS):
        cs = json.loads(C.cases_path(e).read_text())["cases"]
        plan.append([e, sorted(x["id"] for x in cs if x.get("split") == "train")[:BRACKET_PER_EXAM]])
    return plan


def scrape_metrics(base):
    """The spec-decode counters and the request/token counters from the server's /metrics (text format)."""
    url = base.rsplit("/v1", 1)[0] + "/metrics"
    with urllib.request.urlopen(url, timeout=10) as r:
        txt = r.read().decode()
    out = {}
    for ln in txt.splitlines():
        if ln.startswith("#"):
            continue
        m = re.match(r"^(vllm:(?:spec_decode_[a-z_]+|generation_tokens_total|prompt_tokens_total))(\{[^}]*\})?\s+([0-9.eE+-]+)$", ln)
        if m:
            name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
            pos = re.search(r'position="(\d+)"', labels)
            key = name + (f"[{pos.group(1)}]" if pos else "")
            out[key] = out.get(key, 0.0) + val
    return out


def patch(arm):
    """Point lane 22's sitting at this lane: prediction, server flags, port, log dir, metrics before stop."""
    spec = SPEC.get(arm)
    L22.PRED = PRED
    real_command = S.command
    captured = {}

    def command(kind, model, port, **kw):
        cmd = real_command(kind, model, PORT, **kw)
        if spec is not None:
            cmd += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
        if arm == "bs":
            cmd += ["--no-async-scheduling"]
        return cmd

    class Server(S.Server):
        def __init__(self, kind, model, port, log_path, **kw):
            super().__init__(kind, model, PORT, PROBE / Path(log_path).name, **kw)
            captured["log"] = self.log_path

        def start(self, *a, **k):
            # the server runs in its own session: record its group id (= its pid) the moment it exists, so an
            # interrupted driver leaves a number to stop it by (operator rule 6: by number, never by name)
            # (the first Popen inside start() is the server; the watcher's `ps`/`sysctl` calls come after it)
            real_popen = S.subprocess.Popen

            def popen(*pa, **pk):
                proc = real_popen(*pa, **pk)
                if S.subprocess.Popen is popen:
                    S.subprocess.Popen = real_popen
                    PGID_FILE.write_text(f"{proc.pid}\n")
                return proc
            S.subprocess.Popen = popen
            try:
                return super().start(*a, **k)
            finally:
                S.subprocess.Popen = real_popen

        def stop(self):
            try:
                if self.proc is not None and self.proc.poll() is None:
                    captured["metrics"] = scrape_metrics(self.base_url)
            except Exception as exc:          # a missing endpoint is recorded, never silently 0
                captured["metrics_error"] = f"{type(exc).__name__}: {exc}"
            return super().stop()

    S.command = command
    S.Server = Server
    return spec, captured


def acceptance(m):
    """Accepted / drafted tokens from the counters, and mean tokens per verify step (accepted / drafts + 1)."""
    acc, dra, n = (m.get("vllm:spec_decode_num_accepted_tokens_total"), m.get("vllm:spec_decode_num_draft_tokens_total"),
                   m.get("vllm:spec_decode_num_drafts_total"))
    if not dra:
        return None
    return {"accepted_tokens": acc, "draft_tokens": dra, "drafts": n, "acceptance_rate": acc / dra,
            "mean_acceptance_length": (1 + acc / n) if n else None}


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # SIGTERM runs the finally blocks (server stop)
    arm = sys.argv[1]
    if arm not in ("gate", "n", "n5", "b0", "b1", "bs"):
        sys.exit(f"unknown arm {arm}")
    ok, why, commit = _prediction_committed(PRED)
    if not ok:
        sys.exit(f"refused: {why}")
    problems = C.verify_pin()
    if problems:
        sys.exit("refused: wilco pin does not hold:\n  " + "\n  ".join(problems))
    PROBE.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    spec, cap = patch(arm)
    if arm in ("b0", "b1", "bs"):
        bj = PROBE / "bracket.jsonl"
        if bj.exists() and any(json.loads(x).get("phase") == arm for x in bj.read_text().splitlines() if x.strip()):
            sys.exit(f"refused: {arm} already in {bj}")
        name = f"ngram-spec-bracket-{arm}-{SHORT}"
        out = SCRATCH / f"{name}.json"
        doc = L22.sit_s1(MODEL, bracket_plan(), name, out, False, L22.KV_BYTES["a"])
        with bj.open("a") as fh:
            fh.write(json.dumps({"_meta": {"phase": arm, "server_cmd": doc["model"]["server_cmd"],
                                           "server": doc["model"]["server"], "metrics": cap.get("metrics"),
                                           "server_log": str(cap["log"].relative_to(ROOT)), "plan": doc["plan"]}}) + "\n")
            for r in doc["rows"]:
                fh.write(json.dumps({"phase": arm, **r}) + "\n")
        print(f"{arm}: {sum(r['passed'] for r in doc['rows'])}/{len(doc['rows'])} passed; appended to {bj}")
        return 0
    gate = arm == "gate"
    name = f"ngram-spec-{'gate-n' if gate else arm}-{SHORT}"
    out = ROOT / "results" / f"{name}.json"
    if out.exists():
        sys.exit(f"refused: {out} exists; results are never overwritten")
    plan = L22.GATE_PLAN if gate else L22.full_plan()
    tmp = SCRATCH / f"{name}.json"
    doc = L22.sit_s1(MODEL, plan, name, tmp, not gate, L22.KV_BYTES["a"])
    m = cap.get("metrics") or {}
    doc["model"].update({
        "served_by": "vllm 0.34.0 + vllm-metal 0.34.0 (OpenAI server), speculative decoding: vLLM built-in ngram "
                     "(vllm_metal/v1/ngram_proposer.py)",
        "speculative_config": spec,
        "server_log": str(cap["log"].relative_to(ROOT)),
        "server_metrics": m, "server_metrics_error": cap.get("metrics_error"),
        "spec_acceptance": acceptance(m),
        "baseline": "results/vllm-metal-s1-gemma-4-e2b-it-4bit.json (lane 22 S1: same server, speculation off)",
        "lane_script": "scripts/lane23_sit.py (lane22_sit.sit_s1 by import)",
    })
    out.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.unlink()
    ok, msg = results.check(str(out))
    print(msg)
    print("acceptance:", json.dumps(acceptance(m)), "metrics_error:", cap.get("metrics_error"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

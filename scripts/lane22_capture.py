"""Lane 22: capture the first request wilco assembles for each of the 83 cases (no model; stdlib + wilco at the pin).

  LAB_WILCO_DIR=<pin clone> python scripts/lane22_capture.py           # writes the capture and its index
  LAB_WILCO_DIR=<pin clone> python scripts/lane22_capture.py --check   # re-captures; exit 1 if a hash moved

The full capture (the exam's case text) goes to .lab-scratch/lane22-requests.jsonl, git-ignored: the case text is
wilco's, at the pin, and is not copied into this repository. The committed index,
docs/probes/vllm-metal/requests-index.jsonl, keeps per case the exam, id, split, temperature, max_tokens and the sha256
of the messages, so a re-capture proves the load arm sent the same bytes.

A capture adapter stands in for the model: it records (messages, temperature, max_tokens) of the first call per case and
raises, so wilco never grades anything here. The load arm sends these bodies byte for byte; S1 sends what wilco builds
itself, and `lane22_rows.py --check` confirms S1's first call per case had the same prompt as captured (by prompt_tokens
against the control arm, which tokenises the same messages)."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab import cases as C  # noqa: E402
from lab.run import import_wilco_runner  # noqa: E402

OUT = ROOT / ".lab-scratch/lane22-requests.jsonl"
INDEX = ROOT / "docs/probes/vllm-metal/requests-index.jsonl"


class Captured(Exception):
    pass


class Capture:
    def __init__(self):
        self.last = None

    def generate(self, messages, model, temperature=0.0, max_tokens=512):
        self.last = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        raise Captured()


def main():
    problems = C.verify_pin()
    if problems:
        sys.exit("refused: wilco pin does not hold:\n  " + "\n  ".join(problems))
    runner, router = import_wilco_runner()
    cap = Capture()
    real = runner.adapter_for
    runner.adapter_for = lambda *a, **k: cap
    out = []
    try:
        for exam in sorted(C.EXAMS):
            agent = runner.load_agent(exam)
            doc = json.loads(C.cases_path(exam).read_text())
            for case in doc["cases"]:
                cap.last = None
                try:
                    runner.run_exam(agent, {**doc, "cases": [case]}, provider="mlx", model="capture")
                except Captured:
                    pass
                if cap.last is None:
                    sys.exit(f"no request captured for {exam}/{case['id']} (wilco caught the capture?)")
                body = json.dumps(cap.last["messages"], sort_keys=True, ensure_ascii=False)
                out.append({"exam": exam, "case": case["id"], "split": case["split"], **cap.last,
                            "messages_sha256": hashlib.sha256(body.encode()).hexdigest()})
    finally:
        runner.adapter_for = real
    index = "".join(json.dumps({k: v for k, v in r.items() if k != "messages"}) + "\n" for r in out)
    if "--check" in sys.argv:
        ok = INDEX.read_text() == index
        print(("ok: " if ok else "DRIFT: ") + f"{len(out)} requests re-captured against {INDEX.relative_to(ROOT)}")
        return 0 if ok else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    INDEX.write_text(index)
    print(f"{len(out)} requests -> {OUT.relative_to(ROOT)}; index -> {INDEX.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A scripted stand-in for an OpenAI-style /v1/chat/completions server (lane gsm8k-quant, no model).

It records every request body it receives (one JSON line each) and answers from a script:

  --mode record    every answer is the fixed text "The answer is 0." (used to record what lm_eval sends)
  --mode half      needs --key: questions whose test-set index is even get the reference number ("#### N"),
                   the others a wrong number ("#### N+1"). The share scripted correct is printed by --make-key.

The test question is the last "Question: ...\\nAnswer:" block of the last user message (lm_eval's gsm8k doc_to_text).
Standard library only; nothing here loads a model. Usage:

  python3 scripts/gsm8k_quant_fake_server.py --port 18499 --record-to /tmp/x/requests.jsonl --mode record
  python3 scripts/gsm8k_quant_fake_server.py --make-key <gsm8k test jsonl with question/answer> --key-out key.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LAST_Q = re.compile(r"Question: (.*)\nAnswer:\s*$", re.S)


def test_question(messages: list[dict]) -> str:
    """The test question lm_eval appended last (after the five shots)."""
    user = [m for m in messages if m.get("role") == "user"]
    text = user[-1]["content"] if user else ""
    # the shots are "Question: ...\nAnswer: ...\n\n"; the test question is the last "Question:" block
    tail = text.rsplit("Question: ", 1)[-1]
    m = LAST_Q.match("Question: " + tail)
    return m.group(1) if m else tail


def reference_number(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def export_test(out: Path) -> int:
    """Write GSM8K's test split (question, answer) as lm_eval loads it, offline from the venv's cache. Run with the venv:
    HF_HOME=~/.cache/lab-envs/lm-eval-0.4.9.2/hf HF_DATASETS_OFFLINE=1 <venv>/bin/python scripts/gsm8k_quant_fake_server.py --export-test x.jsonl
    """
    import datasets  # only in the lm_eval venv
    ds = datasets.load_dataset("gsm8k", "main", split="test")
    with out.open("w") as f:
        for d in ds:
            f.write(json.dumps({"question": d["question"], "answer": d["answer"]}, ensure_ascii=False) + "\n")
    return len(ds)


def make_key(src: Path) -> dict:
    """question -> {index, number, correct}; even test index = scripted correct."""
    key = {}
    lines = [l for l in src.read_text().split("\n") if l.strip()]
    for i, line in enumerate(lines):
        d = json.loads(line)
        key[d["question"]] = {"index": i, "number": reference_number(d["answer"]), "correct": i % 2 == 0}
    return key


def scripted_answer(key: dict, question: str) -> str:
    k = key.get(question)
    if k is None:
        return "I do not know."
    n = k["number"]
    if not k["correct"]:
        try:
            n = str(int(n) + 1)
        except ValueError:
            n = n + "1"
    return f"Let me work it out step by step.\nSo the result is {n}.\n#### {n}"


class State:
    def __init__(self, record_to: Path | None, mode: str, key: dict | None, delay: float,
                 hang_after: int | None = None):
        self.record_to = record_to
        self.mode = mode
        self.key = key or {}
        self.delay = delay
        self.count = 0
        self.lock = threading.Lock()
        # tests: after this many answers, further requests wait (unanswered, uncounted) until release() is called
        self.hang_after = hang_after
        self.released = threading.Event()

    def release(self) -> None:
        self.hang_after = None
        self.released.set()


def make_handler(state: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/count"):
                self._send(200, {"count": state.count})
            elif self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": "fake", "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send(404, {"error": "only /v1/chat/completions"})
                return
            body = json.loads(raw)
            if state.hang_after is not None and state.count >= state.hang_after:
                state.released.wait()
                self._send(503, {"error": "released after a hang; not answered"})
                return
            if state.delay:
                time.sleep(state.delay)
            msgs = body.get("messages", [])
            if state.mode == "half":
                text = scripted_answer(state.key, test_question(msgs))
            else:
                text = "The answer is 0."
            with state.lock:
                state.count += 1
                if state.record_to is not None:
                    with state.record_to.open("a") as f:
                        f.write(json.dumps(body, ensure_ascii=False, sort_keys=True) + "\n")
            self._send(200, {
                "id": f"fake-{state.count}", "object": "chat.completion", "created": int(time.time()),
                "model": body.get("model", "fake"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": len(text.split()),
                          "total_tokens": len(text.split())},
            })

    return H


def serve(port: int, state: State) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=18499)
    ap.add_argument("--record-to", type=Path)
    ap.add_argument("--mode", choices=["record", "half"], default="record")
    ap.add_argument("--key", type=Path, help="key.json from --make-key (mode half)")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait before each answer")
    ap.add_argument("--hang-after", type=int, help="leave every request after this many answers unanswered")
    ap.add_argument("--make-key", type=Path, help="gsm8k test jsonl (question, answer) -> key")
    ap.add_argument("--key-out", type=Path)
    ap.add_argument("--export-test", type=Path, help="write GSM8K test (question, answer) jsonl; needs the lm_eval venv")
    a = ap.parse_args(argv)
    if a.export_test:
        print(f"exported {export_test(a.export_test)} test questions -> {a.export_test}")
        return 0
    if a.make_key:
        key = make_key(a.make_key)
        correct = sum(v["correct"] for v in key.values())
        out = a.key_out or Path("key.json")
        out.write_text(json.dumps(key, ensure_ascii=False))
        print(f"key: {len(key)} questions, {correct} scripted correct ({100 * correct / len(key):.4f}%) -> {out}")
        return 0
    key = json.loads(a.key.read_text()) if a.key else None
    if a.mode == "half" and not key:
        ap.error("--mode half needs --key")
    srv = serve(a.port, State(a.record_to, a.mode, key, a.delay, a.hang_after))
    print(f"fake server on 127.0.0.1:{a.port} mode={a.mode}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

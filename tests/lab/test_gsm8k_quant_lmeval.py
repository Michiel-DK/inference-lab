"""Lane gsm8k-quant: the runner driving the real lm_eval v0.4.9.2 against a scripted fake server. No model.

Needs the venv ~/.cache/lab-envs/lm-eval-0.4.9.2 with GSM8K (revision 740312add...) in its own HF cache; skipped when it is
absent (or when GSM8K_QUANT_LMEVAL=0). Every lm_eval run here is offline (HF_DATASETS_OFFLINE=1).
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import gsm8k_quant_common as C  # noqa: E402
import gsm8k_quant_fake_server as FS  # noqa: E402

HAVE = C.LM_EVAL_PY.exists() and (C.LM_EVAL_HF_HOME / "datasets").exists()
pytestmark = [
    pytest.mark.skipif(not HAVE, reason="lm_eval venv absent: ~/.cache/lab-envs/lm-eval-0.4.9.2 with GSM8K in its hf/ cache "
                                        "(lane gsm8k-quant builds it; these tests drive the real harness)"),
    pytest.mark.skipif(os.environ.get("GSM8K_QUANT_LMEVAL") == "0", reason="GSM8K_QUANT_LMEVAL=0"),
]
RUNNER = [sys.executable, str(SCRIPTS / "gsm8k_quant_run.py")]


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def server(tmp_path):
    started = []

    def make(mode="record", key=None, hang_after=None, delay=0.0):
        port = _port()
        state = FS.State(tmp_path / f"req-{port}.jsonl", mode, key, delay, hang_after)
        srv = FS.serve(port, state)
        started.append((srv, state))
        return f"http://127.0.0.1:{port}/v1/chat/completions", state

    yield make
    for srv, state in started:
        state.release()
        srv.shutdown()


def _run(tmp_path, url, sit=1, limit=None, stop_at=None, arm="M4", wait=True):
    cmd = RUNNER + ["run", "--arm", arm, "--sit", str(sit), "--root", str(tmp_path / "root"),
                    "--rows-dir", str(tmp_path / "rows"), "--endpoint", url]
    if limit:
        cmd += ["--limit", str(limit)]
    if stop_at:
        cmd += ["--stop-at", stop_at]
    if not wait:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900)


def _requests(state) -> list[dict]:
    p = state.record_to
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


def _wait_count(state, n, timeout=300):
    t0 = time.time()
    while state.count < n:
        assert time.time() - t0 < timeout, f"fake server saw {state.count} < {n}"
        time.sleep(0.05)


def test_full_run_sends_1319_requests_with_the_settings(tmp_path, server):
    url, state = server()
    r = _run(tmp_path, url)
    assert r.returncode == 0, r.stdout + r.stderr
    reqs = _requests(state)
    assert len(reqs) == C.N_QUESTIONS
    settings = {json.dumps({k: v for k, v in q.items() if k != "messages"}, sort_keys=True) for q in reqs}
    assert settings == {json.dumps({"max_tokens": 256, "model": "fake", "seed": 1234,
                                    "stop": ["Question:", "</s>", "<|im_end|>"], "temperature": 0.0}, sort_keys=True)}
    assert all([m["role"] for m in q["messages"]] == ["user"] for q in reqs)
    # the same prompts as the committed per-question file
    committed = {ln.split("\t")[1] for ln in (C.PROBES / "prompts.tsv").read_text().split("\n")[1:] if ln}
    assert {C.messages_sha(q["messages"]) for q in reqs} == committed
    assert len(C.read_rows(tmp_path / "rows" / "M4-sit1.jsonl")) == C.N_QUESTIONS


def test_stop_after_300_then_resume_sends_1019(tmp_path, server):
    url, state = server(hang_after=300)
    p = _run(tmp_path, url, wait=False)
    _wait_count(state, 300)
    time.sleep(1.0)  # lm_eval writes each answer to its cache as it arrives
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=60)
    assert p.returncode != 0
    settings = json.loads((tmp_path / "root" / "M4-sit1" / "settings.json").read_text())
    child = settings["starts"][-1]["lm_eval_pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)  # the runner stopped its lm_eval child by its number
    state.release()
    before = state.count
    assert before == 300
    r = _run(tmp_path, url)
    assert r.returncode == 0, r.stdout + r.stderr
    assert state.count - before == 1019
    assert len(C.read_rows(tmp_path / "rows" / "M4-sit1.jsonl")) == C.N_QUESTIONS


def test_limit_20_then_full_sends_1299(tmp_path, server):
    url, state = server()
    assert _run(tmp_path, url, limit=20).returncode == 0
    assert state.count == 20
    assert not (tmp_path / "rows" / "M4-sit1.jsonl").exists()  # a timing start writes no committed rows
    r = _run(tmp_path, url)
    assert r.returncode == 0, r.stdout + r.stderr
    assert state.count - 20 == 1299


def test_sit2_after_complete_sit1_sends_its_own_1319(tmp_path, server):
    url, state = server()
    assert _run(tmp_path, url, sit=1).returncode == 0
    assert state.count == C.N_QUESTIONS
    assert _run(tmp_path, url, sit=2).returncode == 0
    assert state.count == 2 * C.N_QUESTIONS


def test_stop_at_ends_the_child(tmp_path, server):
    url, state = server(hang_after=50)
    t = time.localtime(time.time() + 8)
    r = _run(tmp_path, url, stop_at=time.strftime("%H:%M:%S", t))
    assert r.returncode == 4, r.stdout + r.stderr
    child = json.loads((tmp_path / "root" / "M4-sit1" / "settings.json").read_text())["starts"][-1]["lm_eval_pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_rows_equal_lm_evals_own_scores_on_scripted_answers(tmp_path, server):
    test = tmp_path / "gsm8k-test.jsonl"
    env = dict(os.environ, HF_HOME=str(C.LM_EVAL_HF_HOME), HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
    subprocess.run([str(C.LM_EVAL_PY), str(SCRIPTS / "gsm8k_quant_fake_server.py"), "--export-test", str(test)],
                   check=True, env=env, capture_output=True)
    key = FS.make_key(test)
    url, state = server(mode="half", key=key)
    r = _run(tmp_path, url, arm="G")
    assert r.returncode == 0, r.stdout + r.stderr  # exit 6 would mean rows != lm_eval's printed scores
    rows = C.read_rows(tmp_path / "rows" / "G-sit1.jsonl")
    assert sum(x["em_flexible"] for x in rows) == 660 and sum(x["em_strict"] for x in rows) == 660
    s = json.loads((tmp_path / "root" / "G-sit1" / "settings.json").read_text())["starts"][-1]
    assert s["lm_eval_flexible"] == s["flexible"] == 660 / 1319


def test_refuses_to_resume_with_other_settings(tmp_path, server):
    url, state = server()
    assert _run(tmp_path, url, limit=5).returncode == 0
    url2, _ = server()
    r = _run(tmp_path, url2)
    assert r.returncode == 3 and "refused" in r.stdout

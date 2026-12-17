"""Lane gsm8k-quant: readout, compare, rows and settings on hand-made data. No model, no lm_eval, no network."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import gsm8k_quant_common as C  # noqa: E402
import gsm8k_quant_compare as CMP  # noqa: E402
import gsm8k_quant_readout as R  # noqa: E402
import gsm8k_quant_run as RUN  # noqa: E402
import gsm8k_quant_fake_server as FS  # noqa: E402


def _rows(flex: list[int], answers: list[str] | None = None, invalid: set[int] = frozenset()) -> list[dict]:
    out = []
    for i, f in enumerate(flex):
        out.append({"doc_id": i, "messages_sha256": f"{i:064x}", "answer": (answers or [f"a{i}"] * len(flex))[i],
                    "strict_extracted": "[invalid]", "flexible_extracted": "[invalid]" if i in invalid else str(i),
                    "target": f"#### {i}", "em_strict": 0.0, "em_flexible": float(f)})
    return out


def _write(d: Path, name: str, rows: list[dict]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    C.write_rows(rows, d / name)


def test_wilson_and_se_match_known_values():
    lo, hi = R.wilson(998, 1319)
    assert abs(100 * lo - 73.29) < 0.05 and abs(100 * hi - 77.94) < 0.05
    # lm_eval's mean_stderr for a 0/1 list: sqrt(p(1-p)/(n-1)); Kurt's Q4_0 75.66 at n 1,319 prints 1.18
    assert round(100 * R.harness_se(998, 1319), 2) == 1.18


def test_mcnemar_exact():
    assert R.mcnemar_exact(0, 0) == 1.0
    assert R.mcnemar_exact(5, 5) == 1.0
    # all 10 discordant one way: 2 * 0.5**10
    assert math.isclose(R.mcnemar_exact(10, 0), 2 / 1024)


def test_readout_gap_tie_and_differing_sit(tmp_path, capsys):
    n = 200
    m4 = [1 if i < 120 else 0 for i in range(n)]            # 60.0
    m8 = [1 if i < 140 else 0 for i in range(n)]            # 70.0: a gap of +10, 20 discordant one way
    g = list(m4)                                            # 60.0: a tie with M4
    d = tmp_path / "rows"
    _write(d, "M4-sit1.jsonl", _rows(m4))
    _write(d, "M4-sit2.jsonl", _rows(m4))                   # byte-equal sit
    answers = [f"a{i}" for i in range(n)]
    answers[7] = "something else"
    _write(d, "M8-sit1.jsonl", _rows(m8))
    _write(d, "M8-sit2.jsonl", _rows(m8, answers=answers))  # one answer differs in bytes
    _write(d, "G-sit1.jsonl", _rows(g, invalid={3}))
    out = tmp_path / "r.json"
    assert R.main(["--rows-dir", str(d), "--json", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["arm_runs"]["M4-sit1"]["flexible"] == 60.0
    assert res["arm_runs"]["M8-sit1"]["flexible"] == 70.0
    assert res["sits"]["M4-sit1-vs-sit2"]["differ"] == 0
    assert res["sits"]["M8-sit1-vs-sit2"]["differ"] == 1
    assert res["sits"]["M8-sit1-vs-sit2"]["first_differing_doc_id"] == 7
    gap = res["pairs"]["M8-M4"]
    assert gap["diff"] == 10.0 and gap["a_right_b_wrong"] == 20 and gap["b_right_a_wrong"] == 0
    assert gap["boot95"][0] > 0 and gap["reading"].startswith("gap of 3.5")
    tie = res["pairs"]["G-M4"]
    assert tie["diff"] == 0.0 and tie["mcnemar_p"] == 1.0 and tie["reading"] == "inside ±2.4"
    text = capsys.readouterr().out
    assert "the rule holds on a public set" in text
    assert "outside 72.4 to 78.9: their cell is not reproduced" in text  # G at 60.0
    assert res["arm_runs"]["G-sit1"]["floor_share"] == 199 / 200


def test_kill_fired_blocks_quoting_for_m4(tmp_path, capsys):
    """G outside 72.4-78.9 and G - M4 = 0: (c) must not say the paper's number may be quoted; (b) carries the label."""
    n = 200
    d = tmp_path / "rows"
    _write(d, "G-sit1.jsonl", _rows([1] * 120 + [0] * 80))   # 60.0: kill fires
    _write(d, "M4-sit1.jsonl", _rows([1] * 120 + [0] * 80))
    _write(d, "M8-sit1.jsonl", _rows([1] * 120 + [0] * 80))
    R.main(["--rows-dir", str(d)])
    text = capsys.readouterr().out
    line_c = next(ln for ln in text.splitlines() if ln.startswith("(c)"))
    line_b = next(ln for ln in text.splitlines() if ln.startswith("(b)"))
    assert "may be quoted" not in line_c and "may not be quoted" in line_c and "not comparable to Kurt" in line_c
    assert "not comparable to Kurt" in line_b
    assert "kill clause fired" in text


def test_g_inside_band_allows_quoting_when_tied(tmp_path, capsys):
    d = tmp_path / "rows"
    _write(d, "G-sit1.jsonl", _rows([1] * 152 + [0] * 48))   # 76.0: inside the band
    _write(d, "M4-sit1.jsonl", _rows([1] * 152 + [0] * 48))
    R.main(["--rows-dir", str(d)])
    text = capsys.readouterr().out
    line_c = next(ln for ln in text.splitlines() if ln.startswith("(c)"))
    assert "may be quoted for the MLX 4-bit pack" in line_c and "not comparable" not in line_c
    assert "kill clause fired" not in text


def test_floor_below_95_reads_not_measured(tmp_path, capsys):
    n = 100
    d = tmp_path / "rows"
    _write(d, "G-sit1.jsonl", _rows([1] * 76 + [0] * 24, invalid=set(range(10))))  # 90% give a number
    R.main(["--rows-dir", str(d)])
    assert "G below its floor: not measured on this build" in capsys.readouterr().out


def test_compare_script_exit_codes(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    C.write_rows(_rows([1, 0, 1]), a)
    C.write_rows(_rows([1, 0, 1]), b)
    assert CMP.main([str(a), str(b)]) == 0
    C.write_rows(_rows([1, 0, 1], answers=["a0", "x", "a2"]), b)
    assert CMP.main([str(a), str(b)]) == 1


def test_rows_from_lm_eval_style_samples(tmp_path):
    """lm_eval v0.4.9.2 writes one record per doc and filter, arguments as a one-element list of the messages JSON."""
    msgs = [{"role": "user", "content": "Question: q\nAnswer:"}]
    recs = []
    for doc, (resp, flex, strict) in enumerate([("#### 18", 1.0, 1.0), ("so 5", 0.0, 0.0)]):
        for filt, em, fr in (("strict-match", strict, "18" if strict else "[invalid]"),
                             ("flexible-extract", flex, "18" if flex else "5")):
            recs.append({"doc_id": doc, "doc": {}, "target": "x\n#### 18",
                         "arguments": {"gen_args_0": {"arg_0": [json.dumps(msgs)], "arg_1": {}}},
                         "resps": [[resp]], "filtered_resps": [fr], "filter": filt, "metrics": ["exact_match"],
                         "exact_match": em})
    p = tmp_path / "samples_gsm8k_x.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    rows = C.rows_from_samples(p)
    assert [r["em_flexible"] for r in rows] == [1.0, 0.0]
    assert rows[0]["messages_sha256"] == C.messages_sha(msgs) == C.messages_sha(json.dumps(msgs))
    assert rows[1]["flexible_extracted"] == "5" and rows[1]["strict_extracted"] == "[invalid]"


def test_settings_refusal(tmp_path):
    ident = RUN.identity("M4", 1, "http://127.0.0.1:1/v1/chat/completions", "default_model")
    RUN.check_settings(tmp_path / "M4-sit1", ident)
    RUN.check_settings(tmp_path / "M4-sit1", ident)  # same settings: fine
    other = dict(ident, base_url="http://127.0.0.1:2/v1/chat/completions")
    with pytest.raises(SystemExit, match="refused"):
        RUN.check_settings(tmp_path / "M4-sit1", other)


def test_stop_time_accepts_seconds():
    t = RUN.stop_time("23:59:30")
    assert (t.hour, t.minute, t.second) == (23, 59, 30)
    assert RUN.stop_time(None) is None


def test_arm_endpoints_and_server_command():
    assert C.arm_endpoint("G") == ("http://127.0.0.1:11434/v1/chat/completions", "llama31-kurt-q4_0")
    assert C.arm_endpoint("M8")[1] == "default_model"
    cmd = RUN.mlx_server_cmd("M4")
    assert cmd[1:4] == ["-m", "mlx_lm", "server"]
    assert cmd[cmd.index("--prompt-cache-size") + 1] == "0"
    assert cmd[cmd.index("--model") + 1].endswith("snapshots/241a666dad6cb93c8ff213d39a7f34a36bf26db4")


def test_fake_server_scripted_answer_is_graded_like_lm_eval():
    key = {"How many?": {"index": 0, "number": "1,200".replace(",", ""), "correct": True},
           "And then?": {"index": 1, "number": "7", "correct": False}}
    assert FS.scripted_answer(key, "How many?").endswith("#### 1200")
    assert FS.scripted_answer(key, "And then?").endswith("#### 8")
    shot = "Question: a\nAnswer: b\n#### 1\n\nQuestion: How many?\nAnswer:"
    assert FS.test_question([{"role": "user", "content": shot}]) == "How many?"


def test_committed_prompt_file_is_whole():
    rows = (C.PROBES / "prompts.tsv").read_text().split("\n")
    body = [r for r in rows[1:] if r]
    assert len(body) == C.N_QUESTIONS
    assert len({r.split("\t")[1] for r in body}) == C.N_QUESTIONS
    smoke = json.loads((C.PROBES / "smoke-doc0.json").read_text())
    assert C.messages_sha(smoke["messages"]) == body[0].split("\t")[1]
    assert int(body[0].split("\t")[2]) == smoke["prompt_tokens_packs"]


def test_smoke_against_a_fake_endpoint(tmp_path, capsys):
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    state = FS.State(tmp_path / "req.jsonl", "record", None, 0.0)
    srv = FS.serve(port, state)
    try:
        rc = RUN.main(["smoke", "--arm", "M4", "--root", str(tmp_path / "root"),
                       "--endpoint", f"http://127.0.0.1:{port}/v1/chat/completions"])
    finally:
        srv.shutdown()
    assert rc == 0
    sent = json.loads((tmp_path / "req.jsonl").read_text().split("\n")[0])
    smoke = json.loads((C.PROBES / "smoke-doc0.json").read_text())
    assert sent["messages"] == smoke["messages"] and sent["max_tokens"] == 256 and sent["seed"] == 1234
    assert sent["stop"] == ["Question:", "</s>", "<|im_end|>"] and sent["temperature"] == 0.0
    line = json.loads((tmp_path / "root" / "smoke" / "M4.jsonl").read_text().split("\n")[0])
    assert line["expected_prompt_tokens"] == 972 and line["mode"] == "chat"
    assert smoke["rendered_without_bos"].startswith("<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge")

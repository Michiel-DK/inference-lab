"""Shared pieces of lane gsm8k-quant: arms, paths, the messages hash, and rows made from lm_eval's own samples file.

Standard library only, so the lab's environment (tests) and the lm_eval venv can both import it. Nothing here loads a model.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROBES = REPO / "docs" / "probes" / "gsm8k-quant"
ROWS_DIR = PROBES / "rows"

HOME = Path(os.path.expanduser("~"))
LM_EVAL_VENV = HOME / ".cache" / "lab-envs" / "lm-eval-0.4.9.2"
LM_EVAL_PY = LM_EVAL_VENV / "bin" / "python"
LM_EVAL_HF_HOME = LM_EVAL_VENV / "hf"  # GSM8K at 740312add..., loaded offline
RUN_ROOT = HOME / ".cache" / "lab-envs" / "gsm8k-quant"  # one directory per arm and sit, outside every checkout
LAB_PY = HOME / ".pyenv" / "versions" / "lewagon" / "bin" / "python3"
HF_HUB = HOME / ".cache" / "huggingface" / "hub"

N_QUESTIONS = 1319
LM_EVAL_VERSION = "0.4.9.2"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
SEED = "0,1234,1234,1234"
MLX_PORT = 18431
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "llama31-kurt-q4_0"
GGUF_SHA256 = "f7ebc346ecc5b4b13b4bcdd8c9ee3913a27dae2495def098babf62694e34d153"

PACKS = {
    "M4": ("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "241a666dad6cb93c8ff213d39a7f34a36bf26db4"),
    "M8": ("mlx-community/Meta-Llama-3.1-8B-Instruct-8bit", "142d428004044c37c441272c91316251d9aecc58"),
}
ARMS = ("G", "M4", "M8")


def pack_dir(arm: str) -> Path:
    repo, rev = PACKS[arm]
    return HF_HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / rev


def arm_endpoint(arm: str) -> tuple[str, str]:
    """(base_url for lm_eval's local-chat-completions, model name sent in the body)."""
    if arm == "G":
        return f"{OLLAMA_URL}/v1/chat/completions", OLLAMA_MODEL
    if arm in PACKS:
        # mlx_lm/server.py maps the body's "default_model" to its --model (no reload by name)
        return f"http://127.0.0.1:{MLX_PORT}/v1/chat/completions", "default_model"
    raise ValueError(f"unknown arm {arm!r}")


def arm_model_id(arm: str) -> str:
    if arm == "G":
        return f"ollama:{OLLAMA_MODEL} (gguf sha256 {GGUF_SHA256})"
    repo, rev = PACKS[arm]
    return f"{repo}@{rev}"


def messages_sha(messages) -> str:
    """sha256 of the messages list in one canonical JSON form (sorted keys, no spaces, UTF-8)."""
    if isinstance(messages, str):
        messages = json.loads(messages)
    canon = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def sample_messages(sample: dict) -> list:
    """The messages lm_eval sent for one sample (`arguments.gen_args_0.arg_0` is a JSON string of the list)."""
    arg0 = sample["arguments"]["gen_args_0"]["arg_0"]
    # v0.4.9.2 logs the chat request as a one-element list holding the JSON string of the messages
    if isinstance(arg0, list) and len(arg0) == 1 and isinstance(arg0[0], str):
        arg0 = arg0[0]
    msgs = json.loads(arg0) if isinstance(arg0, str) else arg0
    if not (isinstance(msgs, list) and all(isinstance(m, dict) for m in msgs)):
        raise ValueError(f"doc {sample.get('doc_id')}: arguments are not a list of messages")
    return msgs


def rows_from_samples(samples_path: Path) -> list[dict]:
    """One row per doc id from lm_eval's samples file (it writes one record per doc and filter)."""
    by_doc: dict[int, dict] = {}
    for line in Path(samples_path).read_text().split("\n"):
        if not line.strip():
            continue
        s = json.loads(line)
        d = s["doc_id"]
        r = by_doc.setdefault(d, {"doc_id": d})
        msgs = sample_messages(s)
        sha = messages_sha(msgs)
        answer = s["resps"][0][0]
        if "messages_sha256" in r and (r["messages_sha256"] != sha or r["answer"] != answer):
            raise ValueError(f"doc {d}: the two filter records disagree on prompt or answer")
        r["messages_sha256"] = sha
        r["answer"] = answer
        r["target"] = s["target"]
        filt = s["filter"]
        key = {"strict-match": "strict", "flexible-extract": "flexible"}[filt]
        fr = s["filtered_resps"]
        r[f"{key}_extracted"] = fr[0] if isinstance(fr, list) else fr
        r[f"em_{key}"] = float(s["exact_match"])
    rows = [by_doc[k] for k in sorted(by_doc)]
    for r in rows:
        missing = {"em_strict", "em_flexible"} - set(r)
        if missing:
            raise ValueError(f"doc {r['doc_id']}: missing {sorted(missing)}")
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["doc_id", "messages_sha256", "answer", "strict_extracted", "flexible_extracted", "target",
            "em_strict", "em_flexible"]
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in keys}, ensure_ascii=False) + "\n")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def lm_eval_scores(results_path: Path) -> dict:
    """The two exact_match values lm_eval printed, from its own results file."""
    res = json.loads(Path(results_path).read_text())["results"]["gsm8k"]
    return {"flexible": res["exact_match,flexible-extract"], "strict": res["exact_match,strict-match"],
            "flexible_stderr": res.get("exact_match_stderr,flexible-extract"),
            "strict_stderr": res.get("exact_match_stderr,strict-match")}


def rel(p: Path) -> str:
    """A path for committed text: relative to the repo, else with the home directory as ~."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        s = str(p)
        return "~" + s[len(str(HOME)):] if s.startswith(str(HOME)) else s

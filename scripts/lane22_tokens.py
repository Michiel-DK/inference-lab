"""Lane 22: is the vLLM server's prompt the lab's prompt, token for token, on all 83 captured requests?

  python scripts/lane22_tokens.py          # starts the vllm server, writes docs/probes/vllm-metal/prompt-ids.json
  python scripts/lane22_tokens.py --check  # re-derives the summary from the committed ids file (no server); exit 1 on drift

Lab side: mlx-lm 0.31.3 `TokenizerWrapper.apply_chat_template(messages, add_generation_prompt=True)`, the call
lab/metering.py makes. Server side: vLLM's `/tokenize` with the same messages and no other key, so the server's own
defaults (lane22_server.command) decide the template path, as they do for S1 and the load arm."""
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
REQ = ROOT / ".lab-scratch/lane22-requests.jsonl"      # scripts/lane22_capture.py; index committed
OUT = ROOT / "docs/probes/vllm-metal/prompt-ids.json"
MODEL = "mlx-community/gemma-4-e2b-it-4bit"


def summary(rows):
    same = [r for r in rows if r["lab_sha256"] == r["vllm_sha256"]]
    return {"requests": len(rows), "identical": len(same), "differ": [f"{r['exam']}/{r['case']}" for r in rows
                                                                       if r not in same]}


def main():
    if "--check" in sys.argv:
        d = json.loads(OUT.read_text())
        got = summary(d["rows"])
        ok = got == d["summary"]
        print(("ok: " if ok else "DRIFT: ") + json.dumps(got))
        return 0 if ok else 1
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_tokenizer
    import lane22_server as S
    tk = load_tokenizer(Path(snapshot_download(MODEL, local_files_only=True)))
    reqs = [json.loads(x) for x in REQ.read_text().splitlines() if x.strip()]
    srv = S.Server("vllm", MODEL, 8000, "/tmp/lab-inf-22/logs/tokens.log")
    rows = []
    try:
        srv.start()
        for r in reqs:
            body = {"model": MODEL, "messages": r["messages"], "add_generation_prompt": True}
            q = urllib.request.Request("http://127.0.0.1:8000/tokenize", data=json.dumps(body).encode(),
                                       headers={"Content-Type": "application/json"})
            v = json.loads(urllib.request.urlopen(q, timeout=120).read())["tokens"]
            a = tk.apply_chat_template(r["messages"], add_generation_prompt=True)
            h = lambda ids: hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()
            rows.append({"exam": r["exam"], "case": r["case"], "lab_n": len(a), "vllm_n": len(v),
                         "lab_sha256": h(a), "vllm_sha256": h(v)})
    finally:
        srv.stop()
    d = {"model": MODEL, "server_cmd": srv.cmd, "rows": rows, "summary": summary(rows)}
    OUT.write_text(json.dumps(d, indent=1) + "\n")
    print(json.dumps(d["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

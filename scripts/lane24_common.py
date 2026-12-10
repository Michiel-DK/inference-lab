"""Lane 24 (divergence-vs-exam): shared pieces of the gate, the reference drive (R) and the forced arms (Q8, Q4).

- `LogprobTap` wraps `mlx_lm.stream_generate` (which `lab.metering.MeteredMLX.generate` imports at call time), like lane 18's tap
  (scripts/lane18_common.py, imported, not edited), and also reads each response's `logprobs` (mlx-lm 0.31.3: the full-vocabulary
  log-probability vector of the position that produced `resp.token`): its argmax and its top 16 (ids and values, sorted by value
  descending, then id). Every response is yielded unchanged; nothing sent to the model changes. The extra reads add host syncs, so
  R's tok/s is instrumented and posted nowhere.
- `forced_pass()` runs a pack over a recorded call (prompt ids + generated ids) through the same `mlx_lm.stream_generate` loop,
  one token at a time, with a sampler that returns the recorded next token whatever the pack prefers. The loop calls the sampler
  once more after the last recorded token (the step after it, whose output is never yielded): there it returns the argmax.
- Values are stored exactly: the raw bits of the logprobs dtype (bfloat16 -> uint16, float32 -> uint32), packed little-endian and
  base64'd; ids as uint32. `scripts/lane24_rows.py` decodes them with the stdlib only.
"""
import base64
import re
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lane18_common as L18  # noqa: E402,F401  (channels(), dump_jsonl_gz(), load_jsonl_gz())

TOPN = 16
SWAP_STOP_MB = 2048.0
PROBES = Path("docs/probes/divergence-vs-exam")
PACKS = {"bf16": "mlx-community/gemma-4-e2b-it-bf16", "8bit": "mlx-community/gemma-4-e2b-it-8bit",
         "4bit": "mlx-community/gemma-4-e2b-it-4bit"}
COMMITTED = {"bf16": "results/quant-gemma-4-e2b-it-bf16.json", "8bit": "results/quant-gemma-4-e2b-it-8bit.json",
             "4bit": "results/dense-gemma-4-e2b-it-4bit.json"}


# ---------------------------------------------------------------- swap watchdog (stops THIS process only, by its own pid)

def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", out).group(1))


def start_watchdog(base_mb, log=sys.stderr):
    import os
    import signal
    import threading
    stop = threading.Event()
    state = {"peak": base_mb}

    def run():
        while not stop.is_set():
            used = swap_used_mb()
            state["peak"] = max(state["peak"], used)
            if used - base_mb > SWAP_STOP_MB:
                print(f"SWAP STOP: used {used:.0f} MB, base {base_mb:.0f} MB (+{used - base_mb:.0f})", file=log, flush=True)
                os.kill(os.getpid(), signal.SIGKILL)
            stop.wait(10)
    t = threading.Thread(target=run, daemon=True)
    t.start()

    def finish():
        stop.set()
        t.join(timeout=15)
        print(f"swap: base {base_mb:.0f} MB, peak {state['peak']:.0f} MB (+{state['peak'] - base_mb:.0f})", file=log,
              flush=True)
        return state["peak"]
    return finish


# ---------------------------------------------------------------- exact encoding

def _bits_view(arr):
    import mlx.core as mx
    if arr.dtype == mx.bfloat16 or arr.dtype == mx.float16:
        return arr.view(mx.uint16), "H"
    if arr.dtype == mx.float32:
        return arr.view(mx.uint32), "I"
    raise TypeError(f"unexpected logprobs dtype {arr.dtype}")


def b64(fmt, values):
    return base64.b64encode(struct.pack(f"<{len(values)}{fmt}", *values)).decode()


def unb64(fmt, s):
    raw = base64.b64decode(s)
    n = len(raw) // struct.calcsize(fmt)
    return list(struct.unpack(f"<{n}{fmt}", raw))


def bits_to_float(bits, code):
    """Stdlib decode of one stored value: code 'H' = bfloat16 bits, 'I' = float32 bits."""
    if code == "H":
        return struct.unpack("<f", struct.pack("<I", bits << 16))[0]
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def dtype_name(arr):
    return str(arr.dtype).replace("mlx.core.", "")


# ---------------------------------------------------------------- per-position reads

def top_read(lp, extra_ids=()):
    """From one full-vocabulary logprobs vector: argmax, own top-16 (ids, bits) sorted by (-value, id), and the bits at each id
    list in extra_ids. Returns python ints only."""
    import mlx.core as mx
    am = mx.argmax(lp)
    part = mx.argpartition(-lp, kth=TOPN - 1)[:TOPN]
    vals = lp[part]
    bits, code = _bits_view(vals)
    extra = []
    for ids in extra_ids:
        e, _ = _bits_view(lp[mx.array(ids, dtype=mx.uint32)])
        extra.append(e)
    mx.eval(am, part, vals, bits, *extra)
    ids_l, v_l, b_l = part.tolist(), vals.tolist(), bits.tolist()
    order = sorted(range(TOPN), key=lambda i: (-v_l[i], ids_l[i]))
    return {"argmax": int(am.item()), "ids": [int(ids_l[i]) for i in order], "bits": [int(b_l[i]) for i in order],
            "extra": [[int(x) for x in e.tolist()] for e in extra], "code": code, "dtype": dtype_name(lp)}


class LogprobTap:
    """One record per stream_generate call: prompt ids, generated ids, finish reason, and per position argmax + own top 16.
    keep_full=True also keeps every full logprobs vector (the gate only)."""

    def __init__(self, keep_full=False):
        self.records, self.keep_full = [], keep_full
        self.tokenizer = None                     # the TokenizerWrapper the lab's adapter passes (its eos set, its markers)

    def wrap(self, real):
        tap = self

        def stream_generate(model, tokenizer, prompt, *args, **kwargs):
            if isinstance(prompt, str):
                raise RuntimeError("lane 24 tap expects token ids from apply_chat_template, got a string")
            rec = {"prompt": [int(x) for x in prompt], "gen": [], "argmax": [], "ids": [], "bits": [], "code": None,
                   "dtype": None, "finish_reason": None, "full": [] if tap.keep_full else None}
            tap.records.append(rec)
            tap.tokenizer = tokenizer
            for resp in real(model, tokenizer, prompt, *args, **kwargs):
                r = top_read(resp.logprobs)
                rec["gen"].append(int(resp.token))
                rec["argmax"].append(r["argmax"])
                rec["ids"].append(r["ids"])
                rec["bits"].append(r["bits"])
                rec["code"], rec["dtype"] = r["code"], r["dtype"]
                if tap.keep_full:
                    rec["full"].append(resp.logprobs)
                rec["finish_reason"] = resp.finish_reason
                yield resp
        return stream_generate


def install_tap(keep_full=False):
    import mlx_lm
    tap = LogprobTap(keep_full)
    mlx_lm.stream_generate = tap.wrap(mlx_lm.stream_generate)
    return tap


def forced_pass(model, tokenizer, prompt_ids, gen_ids, extra_ids_per_pos=(), keep_full=False):
    """Force `gen_ids` after `prompt_ids` through mlx_lm.stream_generate (the real one, not the tap) with max_tokens=len(gen_ids).
    extra_ids_per_pos: a tuple of lists, each len(gen_ids) long, of id lists to read the pack's values at (e.g. R's top 16).
    Returns per position: argmax, own top-16 ids/bits, extra bits; plus the yielded tokens (must equal gen_ids)."""
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    n = len(gen_ids)
    state = {"k": 0}

    def sampler(logprobs):
        k = state["k"]
        state["k"] += 1
        if k < n:
            return mx.array([gen_ids[k]], dtype=mx.uint32)
        return mx.argmax(logprobs, axis=-1)          # the step after the last recorded token: computed, never yielded

    out = {"gen": [], "argmax": [], "ids": [], "bits": [], "extra": [[] for _ in extra_ids_per_pos], "code": None,
           "dtype": None, "finish_reason": None, "full": [] if keep_full else None}
    for k, resp in enumerate(stream_generate(model, tokenizer, prompt_ids, max_tokens=n, sampler=sampler)):
        r = top_read(resp.logprobs, [e[k] for e in extra_ids_per_pos])
        out["gen"].append(int(resp.token))
        out["argmax"].append(r["argmax"])
        out["ids"].append(r["ids"])
        out["bits"].append(r["bits"])
        for j, e in enumerate(r["extra"]):
            out["extra"][j].append(e)
        out["code"], out["dtype"] = r["code"], r["dtype"]
        if keep_full:
            out["full"].append(resp.logprobs)
        out["finish_reason"] = resp.finish_reason
    if out["gen"] != list(gen_ids):
        raise RuntimeError(f"forced pass yielded {len(out['gen'])} tokens that differ from the {n} recorded")
    return out


def flat(rows):
    return [x for r in rows for x in r]

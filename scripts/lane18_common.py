"""Lane 18 (early-exit-settle): shared pieces of the drive, the gate and the lens pass.

- `install_tap()` wraps `mlx_lm.stream_generate` (which `lab.metering.MeteredMLX.generate` imports at call time) with a generator
  that records the prompt ids it is handed and every response's token, and yields every response unchanged. Nothing sent to the
  model changes; the per-call count is checked against `gen_tokens`.
- `channels()` gives each generated token a channel (thinking / answer / marker / end) by mapping `split_thinking`'s character
  state machine onto the tokens' decoded spans.
- `Recorder` replaces each entry of the language model's `layers` list with a thin object whose `__call__` calls the original
  layer, keeps the first element of the returned tuple (sliced to the selected positions) and returns the tuple unchanged. The
  forward loop is not copied.
- `lens_pass()` is the teacher-forced pass over prompt + generated ids, in 2,048-token chunks through `make_prompt_cache`, and the
  per-token reduction (lens top-1 per layer, final margin, cosines), one layer at a time, positions chunked, logits dropped.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

N_LAYERS = 35
LAST = N_LAYERS - 1
CHECKPOINTS = list(range(3, N_LAYERS, 4))       # 3, 7, ..., 31 (TIDE's c = 4 spacing on 35 layers)
PREFILL = 2048                                   # mlx_lm.generate.generate_step's prefill_step_size default
POS_CHUNK = 256                                  # positions per lens projection (262,144 x 256 logits at a time)


# ---------------------------------------------------------------- token tap

class Tap:
    def __init__(self):
        self.records = []        # one per stream_generate call: {"prompt": [...], "gen": [...], "finish_reason": ...}

    def wrap(self, real):
        tap = self

        def stream_generate(model, tokenizer, prompt, *args, **kwargs):
            rec = {"prompt": list(prompt) if not isinstance(prompt, str) else None, "gen": [], "finish_reason": None}
            if rec["prompt"] is None:
                raise RuntimeError("lane 18 tap expects token ids from apply_chat_template, got a string")
            rec["prompt"] = [int(x) for x in rec["prompt"]]
            tap.records.append(rec)
            for resp in real(model, tokenizer, prompt, *args, **kwargs):
                rec["gen"].append(int(resp.token))
                rec["finish_reason"] = resp.finish_reason
                rec["generation_tokens"] = resp.generation_tokens
                yield resp
        return stream_generate


def install_tap():
    import mlx_lm
    tap = Tap()
    mlx_lm.stream_generate = tap.wrap(mlx_lm.stream_generate)
    return tap


# ---------------------------------------------------------------- channels

def token_spans(tokenizer, ids):
    """Character span of each id in decode(ids), by incremental decode. A token whose prefix decode is not a prefix of the
    next one (a multi-byte character split across tokens) gets the span up to where the text stops changing."""
    spans, prev = [], ""
    for k in range(len(ids)):
        cur = tokenizer.decode(ids[:k + 1])
        common = len(prev)
        if not cur.startswith(prev):
            common = 0
            while common < min(len(cur), len(prev)) and cur[common] == prev[common]:
                common += 1
            # re-open the previous span(s) that now decode differently
            for j in range(len(spans) - 1, -1, -1):
                s, e = spans[j]
                if e > common:
                    spans[j] = (min(s, common), common)
                else:
                    break
        spans.append((common, len(cur)))
        prev = cur
    return spans, prev


def char_states(text, think_start, think_end, starts_in_thinking):
    """Per character: 'thinking', 'answer' or 'marker', with lab.metering.split_thinking's state machine."""
    out, i, thinking = [], 0, starts_in_thinking
    while i < len(text):
        mark = think_end if thinking else think_start
        j = text.find(mark, i)
        if j < 0:
            out += ["thinking" if thinking else "answer"] * (len(text) - i)
            break
        out += ["thinking" if thinking else "answer"] * (j - i)
        out += ["marker"] * len(mark)
        i = j + len(mark)
        thinking = not thinking
    return out


def channels(tokenizer, prompt_ids, gen_ids, finish_reason):
    """(channels per gen id, pieces per gen id, content_chars, reasoning_chars) for one call."""
    eos = set(tokenizer.eos_token_ids)
    body = gen_ids[:-1] if (finish_reason == "stop" and gen_ids and gen_ids[-1] in eos) else gen_ids
    spans, text = token_spans(tokenizer, body)
    if tokenizer.has_thinking:
        ptxt = tokenizer.decode(prompt_ids)
        starts_in = ptxt.rfind(tokenizer.think_start) > ptxt.rfind(tokenizer.think_end)
        states = char_states(text, tokenizer.think_start, tokenizer.think_end, starts_in)
    else:
        states = ["answer"] * len(text)
    chans, pieces = [], []
    for (s, e) in spans:
        st = states[s:e]
        if not st:
            chans.append(None)                                 # zero-width piece: placed below
        elif "marker" in st:
            chans.append("marker")
        else:
            chans.append(max(set(st), key=st.count))
        pieces.append(text[s:e])
    # zero-width pieces take the channel of the character that follows them (else the previous token's)
    for k, (s, e) in enumerate(spans):
        if s == e:
            chans[k] = states[s] if s < len(states) else (chans[k - 1] if k else "answer")
    if len(body) < len(gen_ids):
        chans.append("end")
        pieces.append("")
    content = sum(1 for c in states if c == "answer")
    reasoning = sum(1 for c in states if c == "thinking")
    return chans, pieces, content, reasoning


def json_punct(piece):
    """JSON punctuation and whitespace, as defined in the prediction (1 Dec note)."""
    s = "".join(piece.split())
    return all(ch in '{}[]:,"' for ch in s)


# ---------------------------------------------------------------- layer recorder

class _Wrapped:
    def __init__(self, layer, idx, rec):
        self._layer, self._idx, self._rec = layer, idx, rec

    def __getattr__(self, name):               # layer_type, etc. (read by Gemma4TextModel._make_masks each call)
        return getattr(self._layer, name)

    def __call__(self, *args, **kwargs):
        out = self._layer(*args, **kwargs)
        if self._rec.sel is not None:
            self._rec.h[self._idx] = out[0][:, self._rec.sel, :]
        return out


class Recorder:
    def __init__(self, model):
        self.lm = getattr(model, "language_model", model)
        self.inner = self.lm.model
        self.orig = list(self.inner.layers)
        assert len(self.orig) == N_LAYERS, len(self.orig)
        self.sel, self.h = None, {}

    def install(self):
        for i, layer in enumerate(self.orig):
            self.inner.layers[i] = _Wrapped(layer, i, self)

    def remove(self):
        for i, layer in enumerate(self.orig):
            self.inner.layers[i] = layer


# ---------------------------------------------------------------- teacher-forced pass

def forward_chunks(model, seq, positions_wanted, call_fn):
    """Feed seq[:-1] in PREFILL-sized chunks through a fresh prompt cache. For each chunk, `call_fn(chunk_ids, cache, sel,
    first_pos)` runs the model; sel is a list of in-chunk indices of the wanted positions (None if none)."""
    from mlx_lm.models.cache import make_prompt_cache
    import mlx.core as mx
    cache = make_prompt_cache(model)
    inp = seq[:-1]
    out = []
    for start in range(0, len(inp), PREFILL):
        chunk = inp[start:start + PREFILL]
        sel = [p - start for p in positions_wanted if start <= p < start + len(chunk)]
        res = call_fn(mx.array(chunk)[None], cache, sel or None, start)
        out.append((start, sel, res))
        mx.eval([c.state for c in cache])
        mx.clear_cache()
    return out


def lens_pass(model, prompt_ids, gen_ids):
    """Per generated token: dict with tf_top1, margin (softcapped, nats), match bits (int over 35 layers), cos_final and
    cos_prev at CHECKPOINTS. Positions: input position p predicts seq[p+1]; generated token k is predicted at p = P-1+k."""
    import mlx.core as mx
    from mlx_lm.models.gemma4_text import logit_softcap
    rec = Recorder(model)
    lm, inner = rec.lm, rec.inner
    embed, norm, cap = inner.embed_tokens, inner.norm, lm.final_logit_softcapping
    seq = list(prompt_ids) + list(gen_ids)
    P = len(prompt_ids)
    wanted = list(range(P - 1, len(seq) - 1))
    toks = []
    rec.install()
    try:
        def call(chunk, cache, sel, start):
            rec.sel = mx.array(sel) if sel else None
            rec.h = {}
            out = inner(chunk, cache=cache)        # language model's own forward; head applied below per position chunk
            if sel is None:
                mx.eval(out)
                return None
            H = [rec.h[i][0] for i in range(N_LAYERS)]
            mx.eval(H)
            n = len(sel)
            res = {"top1": [], "match": [0] * n, "margin": [], "cos_final": [[None] * len(CHECKPOINTS) for _ in range(n)],
                   "cos_prev": [[None] * len(CHECKPOINTS) for _ in range(n)]}
            h34 = H[LAST].astype(mx.float32)
            n34 = mx.linalg.norm(h34, axis=-1)
            for a in range(0, n, POS_CHUNK):
                b = min(n, a + POS_CHUNK)
                z = embed.as_linear(norm(H[LAST][a:b]))
                zc = logit_softcap(cap, z).astype(mx.float32)
                top1 = mx.argmax(z, axis=-1)
                t2 = mx.topk(zc, 2, axis=-1)
                mx.eval(top1, t2)
                res["top1"] += top1.tolist()
                t2 = t2.tolist()
                res["margin"] += [max(r) - min(r) for r in t2]
                del z, zc
            final = mx.array(res["top1"])
            for l in range(N_LAYERS):
                bits = []
                for a in range(0, n, POS_CHUNK):
                    b = min(n, a + POS_CHUNK)
                    zl = embed.as_linear(norm(H[l][a:b]))
                    t = mx.argmax(zl, axis=-1) == final[a:b]
                    mx.eval(t)
                    bits += t.tolist()
                    del zl
                for i, ok in enumerate(bits):
                    if ok:
                        res["match"][i] |= (1 << l)
                if l in CHECKPOINTS:
                    k = CHECKPOINTS.index(l)
                    hl = H[l].astype(mx.float32)
                    hp = H[l - 1].astype(mx.float32)
                    nl = mx.linalg.norm(hl, axis=-1)
                    cf = (hl * h34).sum(-1) / (nl * n34)
                    cp = (hl * hp).sum(-1) / (nl * mx.linalg.norm(hp, axis=-1))
                    mx.eval(cf, cp)
                    for i, (x, y) in enumerate(zip(cf.tolist(), cp.tolist())):
                        res["cos_final"][i][k] = round(x, 5)
                        res["cos_prev"][i][k] = round(y, 5)
            del H
            rec.h = {}
            mx.clear_cache()
            return res

        chunks = forward_chunks(model, seq, wanted, call)
    finally:
        rec.remove()
        rec.sel, rec.h = None, {}
    for start, sel, res in chunks:
        if res is None:
            continue
        for i, s in enumerate(sel):
            toks.append({"seq_pos": start + s, "tf_top1": res["top1"][i], "margin": round(res["margin"][i], 5),
                         "match": res["match"][i], "cos_final": res["cos_final"][i], "cos_prev": res["cos_prev"][i]})
    assert len(toks) == len(gen_ids), (len(toks), len(gen_ids))
    return toks


def settle_depth(match):
    """Prediction depth: smallest l with every layer l..34 matching (35 = never, only if layer 34 itself mismatched,
    which cannot happen: layer 34's lens IS the reference)."""
    l = LAST
    if not (match >> LAST) & 1:
        return N_LAYERS
    while l > 0 and (match >> (l - 1)) & 1:
        l -= 1
    return l


def first_agree(match):
    for l in range(N_LAYERS):
        if (match >> l) & 1:
            return l
    return N_LAYERS


def label_fire(cos_list, thr=0.98, live_only=False):
    """First checkpoint index (layer) where cos > thr, else None."""
    for k, l in enumerate(CHECKPOINTS):
        if live_only and l < 11:
            continue
        c = cos_list[k]
        if c is not None and c > thr:
            return l
    return None


def dump_jsonl_gz(path, rows):
    import gzip
    import io
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8") as fh:          # mtime 0: the same rows give the same bytes
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def load_jsonl_gz(path):
    import gzip
    with gzip.open(path, "rt") as fh:
        return [json.loads(x) for x in fh if x.strip()]

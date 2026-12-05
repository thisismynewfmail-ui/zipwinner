"""A speed test against the running endpoint: what this computer really does, measured, not estimated.

  * one answer:      time to the first token, and output tokens per second (the engine's own clock when it reports it,
                     else the wall clock from the first token to the last)
  * prompt reading:  a long prompt (about 4,000 tokens), prompt tokens per second
  * several at once: N answers together (N = the request slots), total output tokens per second

Every request goes through the same OpenAI route an app uses (POST /v1/chat/completions, streamed), with thinking off so
the numbers are the answer's own speed.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field

PROMPT = ("Write a detailed, practical guide to keeping a small vegetable garden healthy through a hot summer: watering, "
          "mulch, shade, pests and harvest timing. Use plain sentences.")
FILLER = ("The quick brown fox jumps over the lazy dog while the river runs past the old mill and the farmer counts his "
          "sheep before the evening rain. ")


@dataclass
class Run:
    ok: bool = False
    error: str | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    ttft_s: float | None = None
    total_s: float | None = None
    decode_tok_s: float | None = None          # the engine's clock when it says (timings.predicted_per_second)
    wall_tok_s: float | None = None            # first token to last, on this side
    prompt_tok_s: float | None = None
    drafts_accepted: int | None = None
    drafts_offered: int | None = None


@dataclass
class Result:
    single: list = field(default_factory=list)
    prompt: Run | None = None
    multi: list = field(default_factory=list)
    multi_wall_s: float | None = None
    multi_total_tok_s: float | None = None
    at: float = field(default_factory=time.time)

    def summary(self) -> list[str]:
        out = []
        good = [r for r in self.single if r.ok]
        if good:
            best = max(good, key=lambda r: r.decode_tok_s or r.wall_tok_s or 0)
            speeds = [r.decode_tok_s or r.wall_tok_s or 0 for r in good]
            out.append(f"One answer: {min(speeds):.1f} to {max(speeds):.1f} tok/s output, first token after "
                       f"{min(r.ttft_s or 0 for r in good):.2f} s ({len(good)} runs)")
            if best.drafts_offered:
                out.append(f"  draft layer: {best.drafts_accepted} of {best.drafts_offered} guesses accepted in the best run")
        if self.prompt and self.prompt.ok and self.prompt.prompt_tok_s:
            out.append(f"Prompt reading: {self.prompt.prompt_tok_s:.0f} tok/s ({self.prompt.prompt_tokens:,} tokens)")
        if self.multi:
            okm = [r for r in self.multi if r.ok]
            out.append(f"{len(self.multi)} answers at once: {self.multi_total_tok_s or 0:.1f} tok/s in total "
                       f"({len(okm)} finished, {self.multi_wall_s or 0:.1f} s)")
        bad = [r.error for r in [*self.single, *self.multi, *([self.prompt] if self.prompt else [])] if r and not r.ok]
        if bad:
            out.append(f"Errors: {bad[0]}")
        return out

    def to_json(self) -> dict:
        return asdict(self)


def stream_chat(base: str, key: str | None, model: str, messages: list, max_tokens: int, timeout: float = 900.0) -> Run:
    """One streamed chat request; the time to the first token and the speed, measured here."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True, "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers,
                                 method="POST")
    run = Run()
    t0 = time.perf_counter()
    first = last = None
    usage, timings = None, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"].get("message") or "error")
                for c in chunk.get("choices") or []:
                    d = c.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content"):
                        now = time.perf_counter()
                        first = first or now
                        last = now
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
    except Exception as e:  # noqa: BLE001 - a failed run is reported, not raised
        run.error = f"{type(e).__name__}: {e}"
        return run
    end = time.perf_counter()
    run.ok = first is not None
    if not run.ok:
        run.error = "no tokens came back"
        return run
    run.total_s = end - t0
    run.ttft_s = first - t0
    run.prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)
    run.output_tokens = int((usage or {}).get("completion_tokens") or 0)
    if run.output_tokens > 1 and last and last > first:
        run.wall_tok_s = (run.output_tokens - 1) / (last - first)
    if timings:
        run.decode_tok_s = timings.get("predicted_per_second")
        run.prompt_tok_s = timings.get("prompt_per_second")
        run.drafts_offered = timings.get("draft_n")
        run.drafts_accepted = timings.get("draft_n_accepted")
    return run


def run_bench(base: str, key: str | None, model: str, *, slots: int = 1, rounds: int = 3, max_tokens: int = 512,
              emit=lambda text: None, cancel: threading.Event | None = None) -> Result:
    res = Result()
    emit("warming up (one short answer) ...")
    stream_chat(base, key, model, [{"role": "user", "content": "Say hello."}], 16)
    for i in range(rounds):
        if cancel is not None and cancel.is_set():
            return res
        emit(f"one answer, run {i + 1} of {rounds} ...")
        r = stream_chat(base, key, model, [{"role": "user", "content": PROMPT}], max_tokens)
        res.single.append(r)
        if r.ok:
            emit(f"  {r.decode_tok_s or r.wall_tok_s or 0:.1f} tok/s, first token {r.ttft_s:.2f} s, {r.output_tokens} tokens")
        else:
            emit(f"  failed: {r.error}")
    if cancel is not None and cancel.is_set():
        return res
    emit("prompt reading (about 4,000 tokens) ...")
    long_prompt = FILLER * 160 + "\n\nIn one sentence: what did the fox do?"
    res.prompt = stream_chat(base, key, model, [{"role": "user", "content": long_prompt}], 32)
    if res.prompt.ok:
        emit(f"  {res.prompt.prompt_tok_s or 0:.0f} tok/s over {res.prompt.prompt_tokens:,} tokens")
    if slots > 1 and not (cancel is not None and cancel.is_set()):
        emit(f"{slots} answers at once ...")
        out: list = [None] * slots

        def one(i):
            out[i] = stream_chat(base, key, model, [{"role": "user", "content": f"{PROMPT} (Variant {i + 1}.)"}], max_tokens)
        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(slots)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        res.multi_wall_s = time.perf_counter() - t0
        res.multi = [r for r in out if r is not None]
        tokens = sum(r.output_tokens for r in res.multi if r.ok)
        res.multi_total_tok_s = tokens / res.multi_wall_s if res.multi_wall_s else None
        emit(f"  {res.multi_total_tok_s or 0:.1f} tok/s in total")
    return res

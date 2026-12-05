"""LM Studio's addresses on top of Strata's OpenAI routes, for apps that only know LM Studio.

LM Studio serves the OpenAI routes under /v1 (Strata has them already) and its own REST API under /api/v0:
GET /api/v0/models, GET /api/v0/models/{id}, POST /api/v0/chat/completions, POST /api/v0/completions and
POST /api/v0/embeddings. It also serves the plain text completion route, POST /v1/completions.

All of this is opt-in: the run config's "lmstudio_api" turns it on. The value is true, or an object with facts about
the model that LM Studio's model list shows (arch, quantization, publisher, format, max_context_length). Without the
key every path here answers 404, as before, and nothing else changes.

What each route does here:
- /api/v0/chat/completions is /v1/chat/completions (pictures included). A reply that is not streamed also carries
  LM Studio's "stats", "model_info" and "runtime" objects.
- /v1/completions and /api/v0/completions read the prompt as written: no chat template, no thinking block.
- /v1/embeddings and /api/v0/embeddings answer 501: this server runs a chat model and has no embedding model.
"""
from __future__ import annotations

import time

from serve.server_parts.base import CTX_SLACK, ContextOverflow

POST_ALIASES = {"/api/v0/chat/completions": "/v1/chat/completions",
                "/api/v0/completions": "/v1/completions",
                "/api/v0/embeddings": "/v1/embeddings"}
TEXT_COMPLETION = "/v1/completions"
EMBEDDINGS = "/v1/embeddings"
MODELS = "/api/v0/models"

INFO_TYPES = {"arch": str, "quantization": str, "publisher": str, "format": str, "max_context_length": int}

# LM Studio's names for why a reply ended, from OpenAI's finish_reason
STOP_REASONS = {"stop": "eosFound", "length": "maxPredictedTokensReached", "tool_calls": "toolCalls"}

NO_EMBEDDINGS = ("this server runs a chat model only and has no embedding model; use another server for "
                 "embeddings")


def settings_of(value) -> dict | None:
    """The run config's "lmstudio_api": None when it is off, else the model facts it names (other keys and values of
    the wrong type are left out, so a typo never stops the server)."""
    if value is True:
        return {}
    if not isinstance(value, dict):
        return None
    return {k: v for k, v in value.items()
            if k in INFO_TYPES and isinstance(v, INFO_TYPES[k]) and not isinstance(v, bool) and v not in ("", 0)}


def model_entry(model_id: str, info: dict, *, loaded: bool, context: int, vision: bool) -> dict:
    """One entry of GET /api/v0/models, in LM Studio's shape. "state" is "not-loaded" while the engine is unloaded:
    the next request loads it, as in LM Studio's just-in-time loading."""
    return {"id": model_id, "object": "model", "type": "vlm" if vision else "llm",
            "publisher": info.get("publisher") or "local", "arch": info.get("arch") or "unknown",
            "compatibility_type": info.get("format") or "gguf",
            "quantization": info.get("quantization") or "unknown",
            "state": "loaded" if loaded else "not-loaded",
            "max_context_length": info.get("max_context_length") or context,
            "loaded_context_length": context,
            "capabilities": ["vision"] if vision else []}


def models_list(model_ids: list[str], info: dict, *, loaded: bool, context: int, vision: bool) -> dict:
    return {"object": "list", "data": [model_entry(m, info, loaded=loaded, context=context, vision=vision)
                                       for m in model_ids]}


def with_stats(body: dict, info: dict, *, context: int, started: float, first_at: float | None, ended: float,
               engine_version: str | None) -> dict:
    """A finished chat reply with LM Studio's "stats", "model_info" and "runtime". The times are this server's own
    clock (time.monotonic seconds): `started` when the request began, `first_at` when the first token came back."""
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    choices = body.get("choices") or [{}]
    finish = choices[0].get("finish_reason")
    generated = int(usage.get("completion_tokens") or 0)
    gen_s = max(0.0, ended - first_at) if first_at is not None else None
    speed = timings.get("predicted_per_second")
    if not speed and generated and gen_s:
        speed = generated / gen_s
    stats = {"tokens_per_second": round(float(speed), 2) if speed else 0.0,
             "time_to_first_token": round(first_at - started, 3) if first_at is not None else None,
             "generation_time": round(gen_s, 3) if gen_s is not None else None,
             "stop_reason": STOP_REASONS.get(finish, finish or "eosFound")}
    if timings.get("draft_n") is not None:            # LM Studio's names for speculative decoding
        stats["draft_model"] = "mtp"
        stats["total_draft_tokens_count"] = timings["draft_n"]
        stats["accepted_draft_tokens_count"] = timings.get("draft_n_accepted", 0)
        stats["rejected_draft_tokens_count"] = timings["draft_n"] - timings.get("draft_n_accepted", 0)
    return {**body, "stats": stats,
            "model_info": {"arch": info.get("arch") or "unknown", "quant": info.get("quantization") or "unknown",
                           "format": info.get("format") or "gguf", "context_length": context},
            "runtime": {"name": "strata", "version": engine_version or "unknown", "supported_formats": ["gguf"]}}


def timed(chunks, mark: list):
    """The chunks unchanged; mark[0] becomes the time (time.monotonic) of the first one that carries text or a call."""
    try:
        for c in chunks:
            if mark[0] is None and c is not None:
                delta = ((c.get("choices") or [{}])[0].get("delta") or {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    mark[0] = time.monotonic()
            yield c
    finally:
        close = getattr(chunks, "close", None)
        if close is not None:
            close()


# ---------------------------------------------------------------------------------------------- text completion
def completion_prompt(req: dict) -> str:
    """The prompt of POST /v1/completions: one string (or a list of one). What this server cannot do is a 400 that says
    so, never a quiet change: several prompts, n > 1, echo and suffix (fill-in-the-middle)."""
    prompt = req.get("prompt")
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
        prompt = prompt[0]
    if not isinstance(prompt, str):
        raise ValueError("prompt: send one prompt as a string (lists of prompts and token arrays are not supported)")
    if not prompt:
        raise ValueError("prompt: the prompt is empty")
    for key in ("n", "best_of"):
        if req.get(key) not in (None, 1):
            raise ValueError(f"{key}: only 1 is supported")
    if req.get("echo"):
        raise ValueError("echo: not supported")
    if req.get("logprobs") not in (None, False):
        raise ValueError("logprobs: not supported on /v1/completions; /v1/chat/completions has them")
    if req.get("suffix"):
        raise ValueError("suffix: fill-in-the-middle is not supported")
    if req.get("tools") or req.get("functions"):
        raise ValueError("tools: use /v1/chat/completions for tool calls")
    return prompt


def completion_room(prompt_len: int, limit: int, ctx: int, *, fit: bool) -> int:
    """How many tokens a text completion may write, by the server's own rule (Service.prepare): a prompt is never cut;
    no max_tokens means the rest of the context; a max_tokens past the room is shortened to it ("fit_max_tokens", the
    default) or refused."""
    room = ctx - CTX_SLACK - prompt_len
    if room < 1:
        raise ContextOverflow(f"request exceeds the context window: prompt ({prompt_len} tokens) leaves no room to answer "
                              f"in the context ({ctx}); requests are never truncated", prompt=prompt_len, context=ctx)
    if limit <= 0:
        return room
    if limit > room and not fit:
        raise ContextOverflow(f"request exceeds the context window: prompt ({prompt_len} tokens) + max tokens ({limit}) "
                              f"exceeds the context ({ctx}); send max_tokens {room} or less",
                              prompt=prompt_len, context=ctx, max_new=limit)
    return min(limit, room)


def text_chunk(chunk: dict) -> dict:
    """A chat stream chunk as a text completion chunk (OpenAI's "text_completion" object). Thinking text, if the model
    writes any, is part of the text: a text completion has no separate field for it."""
    choice = (chunk.get("choices") or [{}])[0]
    delta = choice.get("delta") or {}
    out = {"id": "cmpl-" + str(chunk.get("id", "")).removeprefix("chatcmpl-"), "object": "text_completion",
           "created": chunk.get("created"), "model": chunk.get("model"),
           "choices": [{"text": (delta.get("reasoning_content") or "") + (delta.get("content") or ""), "index": 0,
                        "logprobs": None, "finish_reason": choice.get("finish_reason")}]}
    for key in ("usage", "timings"):
        if chunk.get(key) is not None:
            out[key] = chunk[key]
    return out


def text_chunks(chunks):
    """The chat stream as text completion chunks: keep-alives (None) pass through; the opening chunk that only names
    the role, and prompt progress, are left out (they carry no text)."""
    for c in chunks:
        if c is None:
            yield None
            continue
        t = text_chunk(c)
        if t["choices"][0]["text"] or t["choices"][0]["finish_reason"] is not None or "usage" in t:
            yield t


def text_collect(chunks) -> dict:
    """The whole text completion of a request that is not streamed."""
    text, last = [], None
    for c in chunks:
        if c is None:
            continue
        t = text_chunk(c)
        text.append(t["choices"][0]["text"])
        last = t
    if last is None:
        raise ValueError("the model gave no answer")
    out = {**last, "choices": [{**last["choices"][0], "text": "".join(text)}]}
    return out

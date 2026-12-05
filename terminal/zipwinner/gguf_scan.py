"""Read GGUF headers fast and sort the files of a models folder into models.

Only the header is read (memory-mapped): the metadata and the tensor table, never the weights.  Large arrays (the
tokenizer's 248,320 tokens and merges) are not turned into Python objects; their place in the file is kept, so single
entries (the end-of-turn token's text) can still be read.

What a file is, is decided by its content, not by its name:

* a model (or one shard of a split model: ``split.no`` / ``split.count``),
* a picture reader (``general.architecture`` = ``clip``, the llama.cpp "mmproj" file),
* an MTP sidecar (a model file whose only layer is the draft block: ``blk.N.nextn.*``),
* a PLE table (the Qwen4 n-gram table alone: ``per_layer_token_embd.weight`` and nothing else).

The model's own settings come from the same header: the chat template (``tokenizer.chat_template`` and the named
ones), the sampling it was published with (``general.sampling.*``), its context length, its special tokens.
"""
from __future__ import annotations

import json
import mmap
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

GGUF_MAGIC = 0x46554747                  # "GGUF" little-endian

# metadata value types (gguf spec)
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
_SCALAR = {T_U8: ("<B", 1), T_I8: ("<b", 1), T_U16: ("<H", 2), T_I16: ("<h", 2), T_U32: ("<I", 4), T_I32: ("<i", 4),
           T_F32: ("<f", 4), T_BOOL: ("<?", 1), T_U64: ("<Q", 8), T_I64: ("<q", 8), T_F64: ("<d", 8)}

#: an array with more entries than this is not materialized (a reference to its place in the file is kept instead)
SMALL_ARRAY_MAX = 8192

# ggml tensor types: name, (block elements, bytes per block)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}

# llama.cpp's llama_ftype (general.file_type) -> the quant name it means
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
    13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS",
    21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
    29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}

# a quant name inside a file name: UD-Q4_K_XL, Q4_K_M, IQ4_XS, Q8_0, BF16, F16, MXFP4 ...
QUANT_IN_NAME = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?(?:I?Q[1-8](?:_[0-9A-Z]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|TQ[12]_0))(?![A-Za-z0-9])",
                           re.IGNORECASE)
SPLIT_NAME = re.compile(r"^(?P<stem>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)

# general.sampling.* (llama.cpp's sampling metadata) -> the API server's sampling names
GGUF_SAMPLING_KEYS = {
    "general.sampling.temp": "temperature",
    "general.sampling.temperature": "temperature",
    "general.sampling.top_k": "top_k",
    "general.sampling.top_p": "top_p",
    "general.sampling.min_p": "min_p",
    "general.sampling.penalty_repeat": "repetition_penalty",
    "general.sampling.repetition_penalty": "repetition_penalty",
    "general.sampling.penalty_last_n": "penalty_last_n",
    "general.sampling.penalty_present": "presence_penalty",
    "general.sampling.presence_penalty": "presence_penalty",
    "general.sampling.penalty_freq": "frequency_penalty",
    "general.sampling.frequency_penalty": "frequency_penalty",
}
# generation_config.json (Hugging Face) -> the API server's sampling names
HF_SAMPLING_KEYS = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p",
                    "repetition_penalty": "repetition_penalty", "presence_penalty": "presence_penalty",
                    "frequency_penalty": "frequency_penalty"}
#: the sampled path of the engine takes top_k 1..64 (serve/server_parts/http_api.py)
TOP_K_MAX = 64

# Config files that can sit beside a GGUF (a copy of the Hugging Face repo's): read when present
SIDECAR_NAMES = ("config.json", "generation_config.json", "tokenizer_config.json", "chat_template.jinja", "chat_template.json",
                 "preprocessor_config.json", "special_tokens_map.json")

#: the Qwen4-35B-A3B geometry the q4_lite engine is compiled for (engine/include/strata/core/geometries/q4_lite.hpp)
Q4_LITE = {"embedding_length": 2048, "trunk_layers": 40, "expert_count": 256, "expert_used_count": 8, "expert_feed_forward_length": 512}


class GGUFError(ValueError):
    """The file is not a GGUF this reader can read (wrong magic, cut short, an unknown value type)."""


@dataclass
class ArrayRef:
    """A large metadata array that was not materialized: its element type, length and byte offset in the file."""
    elem_type: int
    count: int
    offset: int


@dataclass
class Tensor:
    name: str
    shape: tuple
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, (f"type{self.type_id}", 0, 0))[0]

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int | None:
        t = GGML_TYPES.get(self.type_id)
        if t is None or t[1] <= 0:
            return None
        n = self.n_elements
        return (n // t[1]) * t[2] if n % t[1] == 0 else None


class GGUFHeader:
    """The header of one GGUF file: `metadata` (key -> value; large arrays as ArrayRef) and `tensors`."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.metadata: dict[str, Any] = {}
        self.tensors: list[Tensor] = []
        self.version = 0
        self.alignment = 32
        self.file_size = self.path.stat().st_size
        if self.file_size < 24:
            raise GGUFError(f"{self.path.name}: too short to be a GGUF file")
        with open(self.path, "rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                self._parse(mm)

    # -------------------------------------------------------------------------------- parsing
    def _parse(self, mm) -> None:
        size = len(mm)
        pos = 0

        def need(n: int) -> None:
            if n < 0 or pos + n > size:
                raise GGUFError(f"{self.path.name}: the header ends early (offset {pos:,})")

        def u32() -> int:
            nonlocal pos
            need(4)
            v = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            return v

        def u64() -> int:
            nonlocal pos
            need(8)
            v = struct.unpack_from("<Q", mm, pos)[0]
            pos += 8
            return v

        def string() -> str:
            nonlocal pos
            n = u64()
            need(n)
            s = mm[pos:pos + n].decode("utf-8", "replace")
            pos += n
            return s

        def skip_string() -> None:
            nonlocal pos
            n = u64()
            need(n)
            pos += n

        def value(vtype: int):
            nonlocal pos
            if vtype in _SCALAR:
                fmt, width = _SCALAR[vtype]
                need(width)
                v = struct.unpack_from(fmt, mm, pos)[0]
                pos += width
                return v
            if vtype == T_STR:
                return string()
            if vtype == T_ARR:
                etype = u32()
                count = u64()
                start = pos
                if etype == T_ARR:
                    raise GGUFError(f"{self.path.name}: nested metadata arrays are not supported")
                if etype == T_STR:
                    if count > SMALL_ARRAY_MAX:
                        for _ in range(count):
                            skip_string()
                        return ArrayRef(etype, count, start)
                    return [string() for _ in range(count)]
                if etype not in _SCALAR:
                    raise GGUFError(f"{self.path.name}: unknown array element type {etype}")
                fmt, width = _SCALAR[etype]
                need(count * width)
                pos += count * width
                if count > SMALL_ARRAY_MAX:
                    return ArrayRef(etype, count, start)
                return list(struct.unpack_from("<%d%s" % (count, fmt[1]), mm, start))
            raise GGUFError(f"{self.path.name}: unknown metadata value type {vtype}")

        magic = u32()
        if magic != GGUF_MAGIC:
            raise GGUFError(f"{self.path.name}: not a GGUF file")
        self.version = u32()
        if self.version not in (2, 3):
            raise GGUFError(f"{self.path.name}: GGUF version {self.version} is not supported (2 and 3 are)")
        n_tensors = u64()
        n_kv = u64()
        if n_kv > size // 12 or n_tensors > size // 24:
            raise GGUFError(f"{self.path.name}: the header's counts do not fit the file")
        for _ in range(n_kv):
            key = string()
            vtype = u32()
            self.metadata[key] = value(vtype)
        for _ in range(n_tensors):
            name = string()
            n_dims = u32()
            if n_dims > 8:
                raise GGUFError(f"{self.path.name}: tensor {name} has {n_dims} dimensions")
            need(8 * n_dims)
            shape = struct.unpack_from("<%dQ" % n_dims, mm, pos)
            pos += 8 * n_dims
            type_id = u32()
            offset = u64()
            self.tensors.append(Tensor(name, tuple(int(x) for x in shape), int(type_id), int(offset)))
        align = self.metadata.get("general.alignment")
        if isinstance(align, int) and align > 0:
            self.alignment = align
        self.data_offset = (pos + self.alignment - 1) // self.alignment * self.alignment

    # -------------------------------------------------------------------------------- helpers
    def get(self, key: str, default=None):
        v = self.metadata.get(key, default)
        return default if isinstance(v, ArrayRef) else v

    def arch(self) -> str | None:
        a = self.metadata.get("general.architecture")
        return a if isinstance(a, str) else None

    def arch_key(self, name: str, default=None):
        a = self.arch()
        return self.get(f"{a}.{name}", default) if a else default

    def array_len(self, key: str) -> int | None:
        v = self.metadata.get(key)
        if isinstance(v, ArrayRef):
            return v.count
        return len(v) if isinstance(v, list) else None

    def strings_at(self, key: str, indices: Iterable[int]) -> dict[int, str]:
        """Entries of a string array by index (the large ones are read from the file again, only the asked entries)."""
        want = sorted({int(i) for i in indices if isinstance(i, int) and i >= 0})
        v = self.metadata.get(key)
        if not want or v is None:
            return {}
        if isinstance(v, list):
            return {i: v[i] for i in want if i < len(v) and isinstance(v[i], str)}
        if not isinstance(v, ArrayRef) or v.elem_type != T_STR:
            return {}
        out: dict[int, str] = {}
        with open(self.path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            pos = v.offset
            last = want[-1]
            wanted = set(want)
            for i in range(min(v.count, last + 1)):
                n = struct.unpack_from("<Q", mm, pos)[0]
                pos += 8
                if i in wanted:
                    out[i] = mm[pos:pos + n].decode("utf-8", "replace")
                pos += n
        return out

    def tensor_bytes(self) -> int:
        return sum(t.nbytes or 0 for t in self.tensors)

    def has_tensor(self, name: str) -> bool:
        return any(t.name == name for t in self.tensors)


# ===================================================================================================== one file
@dataclass
class FileInfo:
    """What one GGUF file is, from its header."""
    path: Path
    size: int
    kind: str = "unknown"                 # model | mmproj | mtp | ple | unknown | invalid
    error: str | None = None
    arch: str | None = None
    name: str | None = None
    basename: str | None = None
    finetune: str | None = None
    size_label: str | None = None
    quant: str | None = None
    file_type: int | None = None
    split_no: int | None = None           # 0-based, as llama.cpp writes it
    split_count: int | None = None
    split_tensors: int | None = None
    n_tensors: int = 0
    tensor_bytes: int = 0
    context_length: int | None = None
    block_count: int | None = None
    nextn_layers: int = 0
    embedding_length: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None
    expert_ff: int | None = None
    head_count: int | None = None
    head_count_kv: int | None = None
    has_ple_table: bool = False
    has_mtp_block: bool = False           # the in-file draft block blk.<trunk>.nextn.*
    has_token_embd: bool = False
    ple_bytes: int = 0                    # per_layer_token_embd.weight (read from RAM by the engine, never put on a card)
    mtp_bytes: int = 0                    # the in-file draft block blk.<trunk>.* (the drafter runtime is built from it)
    expert_bytes: int = 0                 # the trunk's routed experts (*_exps.*): the engine's expert arena in RAM
    chat_template: str | None = None
    chat_templates: dict = field(default_factory=dict)   # named templates: tokenizer.chat_template.<name>
    sampling: dict = field(default_factory=dict)          # the server's names, from general.sampling.*
    sampling_raw: dict = field(default_factory=dict)      # every general.sampling.* key as stored
    tokenizer_model: str | None = None
    tokenizer_pre: str | None = None
    vocab_size: int | None = None
    bos_id: int | None = None
    eos_id: int | None = None
    eot_id: int | None = None
    pad_id: int | None = None
    add_bos: bool | None = None
    add_eos: bool | None = None
    special_tokens: dict = field(default_factory=dict)    # id -> text of bos / eos / eot / pad
    clip: dict = field(default_factory=dict)               # mmproj facts: projector, image size, vision / audio
    quant_mix: dict = field(default_factory=dict)          # tensor type -> count
    license: str | None = None

    @property
    def is_split(self) -> bool:
        return bool(self.split_count and self.split_count > 1)

    @property
    def trunk_layers(self) -> int | None:
        return (self.block_count - self.nextn_layers) if self.block_count else None


def quant_from_name(name: str) -> str | None:
    """The quant a file name says (`...-UD-Q4_K_XL-00001-of-00002.gguf` -> UD-Q4_K_XL); None when it says none."""
    stem = SPLIT_NAME.sub(lambda m: m.group("stem") + ".gguf", name)
    stem = stem[:-5] if stem.lower().endswith(".gguf") else stem
    found = None
    for m in QUANT_IN_NAME.finditer(stem):
        found = m.group(1)                    # the last one: "Qwen4-35B-A3B-Q4_K_M" names the quant at the end
    return found.upper() if found else None


def _dominant_type(header: GGUFHeader) -> str | None:
    by_bytes: dict[str, int] = {}
    for t in header.tensors:
        if t.name.endswith("_exps.weight") or ".ffn_" in t.name or ".attn_" in t.name:
            by_bytes[t.type_name] = by_bytes.get(t.type_name, 0) + (t.nbytes or 0)
    return max(by_bytes, key=by_bytes.get) if by_bytes else None


def sampling_from_gguf(meta_get) -> tuple[dict, dict]:
    """(the server's sampling defaults, every general.sampling.* entry as stored) from a header's `get`."""
    raw, out = {}, {}
    for key in list(GGUF_SAMPLING_KEYS) + ["general.sampling.sequence", "general.sampling.mirostat", "general.sampling.mirostat_tau",
                                           "general.sampling.mirostat_eta", "general.sampling.xtc_probability", "general.sampling.xtc_threshold"]:
        v = meta_get(key)
        if v is None:
            continue
        raw[key] = v
        canon = GGUF_SAMPLING_KEYS.get(key)
        if canon and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[canon] = v
    return clean_sampling(out), raw


def clean_sampling(values: dict) -> dict:
    """Sampling values the API server accepts (serve/server_parts/http_api.py sampling_defaults_from_config): top_k 0 means "off" (left
    out), top_k above 64 is clamped to 64, a penalty_last_n of -1 or 0 (the whole context / off) is left out, bad values dropped."""
    out = {}
    for k, v in values.items():
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if k == "temperature" and v >= 0:
            out[k] = round(float(v), 6)
        elif k in ("top_p",) and 0 < v <= 1:
            out[k] = round(float(v), 6)
        elif k == "min_p" and 0 <= v <= 1:
            out[k] = round(float(v), 6)
        elif k == "top_k" and int(v) >= 1:
            out[k] = min(int(v), TOP_K_MAX)
        elif k == "repetition_penalty" and v > 0:
            out[k] = round(float(v), 6)
        elif k in ("presence_penalty", "frequency_penalty") and v >= 0:
            out[k] = round(float(v), 6)
        elif k == "penalty_last_n" and int(v) > 0:
            out[k] = int(v)
    return out


def read_file(path: str | os.PathLike) -> FileInfo:
    """FileInfo of one .gguf file; never raises (an unreadable file is kind "invalid" with the reason)."""
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as e:
        return FileInfo(p, 0, kind="invalid", error=str(e))
    info = FileInfo(p, size)
    try:
        h = GGUFHeader(p)
    except (GGUFError, OSError, ValueError, struct.error) as e:
        info.kind, info.error = "invalid", str(e)
        return info
    g = h.get
    info.arch = h.arch()
    info.name = g("general.name")
    info.basename = g("general.basename")
    info.finetune = g("general.finetune")
    info.size_label = g("general.size_label")
    info.license = g("general.license")
    ft = g("general.file_type")
    info.file_type = ft if isinstance(ft, int) else None
    info.split_no = g("split.no")
    info.split_count = g("split.count")
    info.split_tensors = g("split.tensors.count")
    info.n_tensors = len(h.tensors)
    info.tensor_bytes = h.tensor_bytes()
    info.context_length = h.arch_key("context_length")
    info.block_count = h.arch_key("block_count")
    info.nextn_layers = int(h.arch_key("nextn_predict_layers", 0) or 0)
    info.embedding_length = h.arch_key("embedding_length")
    info.expert_count = h.arch_key("expert_count")
    info.expert_used_count = h.arch_key("expert_used_count")
    info.expert_ff = h.arch_key("expert_feed_forward_length")
    info.head_count = h.arch_key("attention.head_count")
    info.head_count_kv = h.arch_key("attention.head_count_kv")
    names = {t.name for t in h.tensors}
    info.has_ple_table = "per_layer_token_embd.weight" in names
    info.has_token_embd = "token_embd.weight" in names
    trunk = info.trunk_layers
    if trunk is not None and info.nextn_layers > 0:
        info.has_mtp_block = any(n.startswith(f"blk.{trunk}.nextn.") for n in names)
    else:
        info.has_mtp_block = any(".nextn." in n for n in names)
    mtp_prefix = f"blk.{trunk}." if (trunk is not None and info.nextn_layers > 0) else None
    for t in h.tensors:
        if t.name == "per_layer_token_embd.weight":
            info.ple_bytes += t.nbytes or 0
        elif mtp_prefix and t.name.startswith(mtp_prefix):
            info.mtp_bytes += t.nbytes or 0
        elif "_exps." in t.name:
            info.expert_bytes += t.nbytes or 0
    mix: dict[str, int] = {}
    for t in h.tensors:
        mix[t.type_name] = mix.get(t.type_name, 0) + 1
    info.quant_mix = dict(sorted(mix.items(), key=lambda kv: -kv[1]))
    # the chat template(s)
    tpl = g("tokenizer.chat_template")
    info.chat_template = tpl if isinstance(tpl, str) and tpl.strip() else None
    for k, v in h.metadata.items():
        if k.startswith("tokenizer.chat_template.") and isinstance(v, str):
            info.chat_templates[k[len("tokenizer.chat_template."):]] = v
    info.sampling, info.sampling_raw = sampling_from_gguf(g)
    info.tokenizer_model = g("tokenizer.ggml.model")
    info.tokenizer_pre = g("tokenizer.ggml.pre")
    info.vocab_size = h.array_len("tokenizer.ggml.tokens")
    for attr, key in (("bos_id", "tokenizer.ggml.bos_token_id"), ("eos_id", "tokenizer.ggml.eos_token_id"),
                      ("eot_id", "tokenizer.ggml.eot_token_id"), ("pad_id", "tokenizer.ggml.padding_token_id")):
        v = g(key)
        setattr(info, attr, v if isinstance(v, int) else None)
    ab, ae = g("tokenizer.ggml.add_bos_token"), g("tokenizer.ggml.add_eos_token")
    info.add_bos = ab if isinstance(ab, bool) else None
    info.add_eos = ae if isinstance(ae, bool) else None
    ids = [i for i in (info.bos_id, info.eos_id, info.eot_id, info.pad_id) if isinstance(i, int)]
    try:
        info.special_tokens = h.strings_at("tokenizer.ggml.tokens", ids)
    except (OSError, ValueError, struct.error):
        info.special_tokens = {}
    # what the file is
    if info.arch == "clip" or any(k.startswith("clip.") for k in h.metadata):
        info.kind = "mmproj"
        info.clip = {k[5:]: v for k, v in h.metadata.items() if k.startswith("clip.") and not isinstance(v, (ArrayRef, list))}
        info.clip["has_vision"] = bool(g("clip.has_vision_encoder", any(n.startswith("v.") for n in names)))
        info.clip["has_audio"] = bool(g("clip.has_audio_encoder", any(n.startswith("a.") for n in names)))
        info.clip["projector"] = g("clip.projector_type") or g("clip.vision.projector_type")
    elif info.arch and info.is_split:
        info.kind = "model"                    # one part of a split model, whatever tensors it holds (Unsloth's part 2 is the PLE table alone)
    elif (info.has_ple_table and len(h.tensors) == 1) or info.arch == "strata-ple":
        info.kind = "ple"                      # the PLE table kept as a file of its own
    elif info.nextn_layers > 0 and info.has_mtp_block and not info.is_split and not any(n.startswith("blk.0.") for n in names):
        info.kind = "mtp"                      # only the draft block (Unsloth's MTP/mtp-*.gguf)
    elif info.arch:
        info.kind = "model"                    # a model, or one part of a split model (a later part can hold no layer 0)
    info.quant = quant_from_name(p.name) or FILE_TYPES.get(info.file_type or -1) or _dominant_type(h)
    if info.kind == "mmproj" and info.quant is None:
        info.quant = _dominant_type(h) or (next(iter(info.quant_mix), None))
    return info


# ===================================================================================================== models
@dataclass
class Model:
    """One model choice: a single GGUF, or a split set (every shard), with what goes with it."""
    key: str                          # stable id (folder + file stem, lower case)
    title: str                        # the model's name as the file says it
    quant: str
    folder: Path
    files: list                       # Path of every shard, in order
    head: FileInfo                    # the first shard's header facts
    total_bytes: int = 0
    missing: list = field(default_factory=list)     # shard file names that are not there
    mmproj: list = field(default_factory=list)      # FileInfo of picture readers found for it (best first)
    mtp_sidecars: list = field(default_factory=list)
    ple_file: Path | None = None      # the file that holds per_layer_token_embd.weight
    has_mtp_block: bool = False       # some shard holds the in-file draft block
    sidecars: dict = field(default_factory=dict)    # name -> Path of config files beside it
    generation_config: dict = field(default_factory=dict)
    family: str | None = None         # "qwen4-35b-a3b" when the engine runs it
    supported: bool = False
    reason: str = ""
    infos: list = field(default_factory=list)       # FileInfo of every shard

    @property
    def context_length(self) -> int | None:
        return self.head.context_length

    @property
    def trunk_bytes(self) -> int:
        """The weights the cards hold: every tensor but the PLE table and the in-file draft block."""
        return sum(max(0, i.tensor_bytes - i.ple_bytes - i.mtp_bytes) for i in self.infos)

    @property
    def ple_bytes(self) -> int:
        return sum(i.ple_bytes for i in self.infos)

    @property
    def expert_bytes(self) -> int:
        """The routed experts of the trunk: what the engine keeps in RAM as its expert arena (and pins for the cards)."""
        return sum(i.expert_bytes for i in self.infos)

    @property
    def mtp_shard(self):
        """The part that holds the in-file draft block (its first tensor), or None."""
        return next((i for i in self.infos if i.has_mtp_block), None)

    @property
    def chat_template(self) -> str | None:
        return self.head.chat_template

    def sampling(self) -> dict:
        """The sampling the model was published with: general.sampling.* of the GGUF first, generation_config.json beside it fills
        what the GGUF does not say."""
        out = dict(self.head.sampling)
        for k, v in clean_sampling(self.generation_config).items():
            out.setdefault(k, v)
        return out

    def sampling_source(self) -> str:
        if self.head.sampling:
            return "GGUF (general.sampling.*)" + (" + generation_config.json" if self.generation_config else "")
        if self.generation_config:
            return "generation_config.json beside the model"
        return "none in the file"


def _model_family(info: FileInfo) -> tuple[str | None, bool, str]:
    """(family, supported, reason) of a model file for the engines ZipWinner runs."""
    arch = info.arch or "?"
    if arch != "qwen4exp":
        return None, False, (f"architecture {arch!r}: this engine runs Qwen4-35B-A3B GGUFs (architecture qwen4exp); "
                             "other models are listed but cannot be served here")
    geo = Q4_LITE
    trunk = info.trunk_layers
    wrong = []
    if info.embedding_length not in (None, geo["embedding_length"]):
        wrong.append(f"hidden size {info.embedding_length} (needs {geo['embedding_length']})")
    if trunk not in (None, geo["trunk_layers"]):
        wrong.append(f"{trunk} layers (needs {geo['trunk_layers']})")
    if info.expert_count not in (None, geo["expert_count"]):
        wrong.append(f"{info.expert_count} experts (needs {geo['expert_count']})")
    if info.expert_ff not in (None, geo["expert_feed_forward_length"]):
        wrong.append(f"expert width {info.expert_ff} (needs {geo['expert_feed_forward_length']})")
    if wrong:
        big = (info.block_count or 0) >= 48 or (info.expert_count or 0) >= 512
        what = "Qwen3.8-Flash-Next (use `strata launch` for it)" if big else "another qwen4exp size"
        return None, False, f"{what}: " + ", ".join(wrong) + " - the Qwen4-35B-A3B engine is compiled for one size"
    return "qwen4-35b-a3b", True, "Qwen4-35B-A3B (the q4_lite engine)"


def _mmproj_rank(info: FileInfo) -> tuple:
    q = (info.quant or "").upper()
    order = {"F32": 0, "BF16": 1, "F16": 2, "Q8_0": 3}
    return (0 if info.clip.get("has_vision", True) else 1, order.get(q, 9), -info.size)


def _read_json(p: Path) -> dict:
    try:
        v = json.loads(p.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-.")
    return s or "model"


_CACHE: dict[tuple, FileInfo] = {}


def read_file_cached(path: Path) -> FileInfo:
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return read_file(path)
    got = _CACHE.get(key)
    if got is None:
        got = _CACHE[key] = read_file(path)
    return got


@dataclass
class Scan:
    folder: Path
    models: list = field(default_factory=list)
    other: list = field(default_factory=list)      # FileInfo of files that are not models (invalid, lone PLE tables ...)
    problems: list = field(default_factory=list)   # plain sentences

    def by_key(self, key: str) -> Model | None:
        return next((m for m in self.models if m.key == key), None)


#: folders the scan never enters: hidden ones and ZipWinner's own prepared files
SKIP_DIRS = {".zipwinner", "__pycache__"}
MAX_DEPTH = 4


def gguf_files(folder: Path) -> list[Path]:
    out: list[Path] = []

    def walk(d: Path, depth: int) -> None:
        try:
            entries = sorted(d.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for e in entries:
            if e.name.startswith(".") or e.name in SKIP_DIRS:
                continue
            if e.is_dir():
                if depth < MAX_DEPTH:
                    walk(e, depth + 1)
            elif e.suffix.lower() == ".gguf" and e.is_file():
                out.append(e)
    walk(Path(folder), 0)
    return out


def scan(folder: str | os.PathLike) -> Scan:
    """Every model in `folder` (and its sub-folders, up to four deep): split sets put together, picture readers, MTP sidecars and the
    PLE table matched to the model in the same folder (or the folder above it)."""
    root = Path(folder).expanduser()
    result = Scan(root)
    if not root.is_dir():
        result.problems.append(f"the models folder {root} does not exist yet: create it and put the model's .gguf files in it")
        return result
    infos = [read_file_cached(p) for p in gguf_files(root)]
    mmprojs = [i for i in infos if i.kind == "mmproj"]
    mtps = [i for i in infos if i.kind == "mtp"]
    ples = [i for i in infos if i.kind == "ple"]
    result.other += [i for i in infos if i.kind in ("invalid", "unknown")]
    for i in infos:
        if i.kind == "invalid":
            result.problems.append(f"{i.path.name}: {i.error}")
    # split sets: (folder, stem, count) -> shards
    groups: dict[tuple, list[FileInfo]] = {}
    for i in infos:
        if i.kind != "model":
            continue
        m = SPLIT_NAME.match(i.path.name)
        if i.is_split or m:
            stem = m.group("stem") if m else i.path.stem
            count = i.split_count or (int(m.group("count")) if m else 1)
            groups.setdefault((str(i.path.parent), stem, count), []).append(i)
        else:
            groups.setdefault((str(i.path.parent), i.path.stem, 1), []).append(i)
    for (parent, stem, count), shards in sorted(groups.items()):
        shards.sort(key=lambda s: (s.split_no if isinstance(s.split_no, int) else _shard_no(s.path.name)))
        folder_p = Path(parent)
        expected = []
        if count > 1:
            m = SPLIT_NAME.match(shards[0].path.name)
            ext = shards[0].path.suffix
            base = m.group("stem") if m else stem
            expected = [f"{base}-{n:05d}-of-{count:05d}{ext}" for n in range(1, count + 1)]
        have = {s.path.name for s in shards}
        missing = [e for e in expected if e not in have]
        head = next((s for s in shards if (s.split_no or 0) == 0 or _shard_no(s.path.name) == 1), shards[0])
        title = head.name or head.basename or stem
        quant = head.quant or next((s.quant for s in shards if s.quant), None) or "?"
        rel = folder_p.relative_to(root) if folder_p != root and root in folder_p.parents else Path(".")
        key = _slug(f"{rel.as_posix()}/{stem}" if str(rel) != "." else stem)
        model = Model(key=key, title=str(title), quant=str(quant), folder=folder_p, files=[s.path for s in shards], head=head,
                      total_bytes=sum(s.size for s in shards), missing=missing, infos=shards)
        model.has_mtp_block = any(s.has_mtp_block for s in shards)
        ple = next((s.path for s in shards if s.has_ple_table), None)
        if ple is None:                           # a PLE table kept beside the model as its own file
            near = [p for p in ples if p.path.parent in (folder_p, folder_p.parent) or folder_p in p.path.parents]
            ple = near[0].path if near else None
        model.ple_file = ple

        def near(fi: FileInfo) -> bool:
            return fi.path.parent == folder_p or fi.path.parent.parent == folder_p or folder_p.parent == fi.path.parent
        model.mmproj = sorted((x for x in mmprojs if near(x)), key=_mmproj_rank)
        model.mtp_sidecars = [x for x in mtps if near(x)]
        for name in SIDECAR_NAMES:
            for d in (folder_p, folder_p.parent):
                if (d / name).is_file():
                    model.sidecars[name] = d / name
                    break
        if "generation_config.json" in model.sidecars:
            gen = _read_json(model.sidecars["generation_config.json"])
            if gen.get("do_sample") is False:
                gen = {**gen, "temperature": 0.0}
            model.generation_config = {HF_SAMPLING_KEYS[k]: v for k, v in gen.items() if k in HF_SAMPLING_KEYS}
        model.family, model.supported, model.reason = _model_family(head)
        if missing:
            model.supported = False
            model.reason = f"{len(missing)} of {count} parts are missing: " + ", ".join(missing[:3]) + (" ..." if len(missing) > 3 else "")
        elif model.family == "qwen4-35b-a3b" and model.ple_file is None:
            model.supported = False
            model.reason = "no file holds the PLE table (per_layer_token_embd.weight): copy the model's other part(s) into the folder"
        result.models.append(model)
    titles: dict[str, int] = {}
    for m in result.models:                            # two folders with the same file name: the key stays unique
        titles[m.key] = titles.get(m.key, 0) + 1
        if titles[m.key] > 1:
            m.key = f"{m.key}-{titles[m.key]}"
    result.models.sort(key=lambda m: (not m.supported, m.title.lower(), m.quant))
    return result


def _shard_no(name: str) -> int:
    m = SPLIT_NAME.match(name)
    return int(m.group("no")) if m else 1


def human_bytes(n: int | float | None) -> str:
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"

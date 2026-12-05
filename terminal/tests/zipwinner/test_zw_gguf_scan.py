"""zipwinner/gguf_scan.py: GGUF headers read from small synthetic files written byte by byte (no model, no GPU)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from zipwinner import gguf_scan as G

# ------------------------------------------------------------------------------------------------ a tiny GGUF writer
U32, I32, F32, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _val(vtype: int, v) -> bytes:
    if vtype == U32:
        return struct.pack("<I", v)
    if vtype == I32:
        return struct.pack("<i", v)
    if vtype == F32:
        return struct.pack("<f", v)
    if vtype == BOOL:
        return struct.pack("<?", v)
    if vtype == U64:
        return struct.pack("<Q", v)
    if vtype == STR:
        return _s(v)
    raise ValueError(vtype)


def kv(key: str, v, vtype: int | None = None, etype: int | None = None) -> bytes:
    if isinstance(v, list):
        etype = etype or (STR if v and isinstance(v[0], str) else I32)
        body = struct.pack("<IQ", etype, len(v)) + b"".join(_val(etype, x) for x in v)
        return _s(key) + struct.pack("<I", ARR) + body
    if vtype is None:
        vtype = BOOL if isinstance(v, bool) else U32 if isinstance(v, int) else F32 if isinstance(v, float) else STR
    return _s(key) + struct.pack("<I", vtype) + _val(vtype, v)


def write_gguf(path: Path, meta: dict, tensors: list[tuple[str, tuple, int]] | None = None, *, types: dict | None = None) -> Path:
    """meta: key -> value (int -> u32, float -> f32, str, bool, list); tensors: (name, shape, ggml type id)."""
    tensors = tensors or []
    types = types or {}
    kvs = b"".join(kv(k, v, types.get(k)) for k, v in meta.items())
    infos, off = b"", 0
    for name, shape, tid in tensors:
        infos += _s(name) + struct.pack("<I", len(shape)) + struct.pack("<%dQ" % len(shape), *shape) + struct.pack("<IQ", tid, off)
        blk, bsz = G.GGML_TYPES[tid][1:]
        n = 1
        for d in shape:
            n *= d
        off += (n // blk) * bsz
        off = (off + 31) // 32 * 32
    head = struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(tensors), len(meta)) + kvs + infos
    pad = (-len(head)) % 32
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(head + b"\0" * pad)
        f.truncate(len(head) + pad + off)               # the weights: a hole of the right size
    return path


TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"


def qwen4_meta(**over) -> dict:
    m = {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B-Uncensored", "general.file_type": 15,
         "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1, "qwen4exp.context_length": 262144,
         "qwen4exp.embedding_length": 2048, "qwen4exp.expert_count": 256, "qwen4exp.expert_used_count": 8,
         "qwen4exp.expert_feed_forward_length": 512, "qwen4exp.attention.head_count": 16, "qwen4exp.attention.head_count_kv": 2,
         "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
         "tokenizer.ggml.tokens": ["<a>", "<b>", "<|im_end|>", "<|endoftext|>"],
         "tokenizer.ggml.eos_token_id": 2, "tokenizer.ggml.padding_token_id": 3, "tokenizer.ggml.add_bos_token": False,
         "tokenizer.chat_template": TEMPLATE}
    m.update(over)
    return {k: v for k, v in m.items() if v is not None}


TRUNK_TENSORS = [("token_embd.weight", (2048, 64), 8), ("blk.0.attn_q.weight", (2048, 64), 12), ("blk.0.ffn_gate_exps.weight", (2048, 512, 4), 12),
                 ("blk.40.nextn.eh_proj.weight", (4096, 2048), 8), ("blk.40.ffn_up_exps.weight", (2048, 512, 4), 8),
                 ("per_layer_token_embd.weight", (64, 32), 20)]


# ------------------------------------------------------------------------------------------------ one file
def test_header_reads_metadata_template_and_special_tokens(tmp_path):
    p = write_gguf(tmp_path / "m" / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", qwen4_meta(), TRUNK_TENSORS)
    h = G.GGUFHeader(p)
    assert h.arch() == "qwen4exp" and h.version == 3
    assert h.arch_key("context_length") == 262144
    assert [t.name for t in h.tensors][0] == "token_embd.weight"
    assert h.tensors[1].type_name == "Q4_K"
    info = G.read_file(p)
    assert info.kind == "model"
    assert info.chat_template == TEMPLATE
    assert info.eos_id == 2 and info.special_tokens[2] == "<|im_end|>" and info.special_tokens[3] == "<|endoftext|>"
    assert info.vocab_size == 4 and info.add_bos is False
    assert info.trunk_layers == 40 and info.has_mtp_block and info.has_ple_table
    assert info.quant == "Q4_K_M"


def test_large_token_array_is_not_materialized_but_entries_can_be_read(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "SMALL_ARRAY_MAX", 3)
    toks = [f"t{i}" for i in range(10)]
    p = write_gguf(tmp_path / "big.gguf", qwen4_meta(**{"tokenizer.ggml.tokens": toks, "tokenizer.ggml.eos_token_id": 7}))
    h = G.GGUFHeader(p)
    assert isinstance(h.metadata["tokenizer.ggml.tokens"], G.ArrayRef)
    assert h.array_len("tokenizer.ggml.tokens") == 10
    assert h.strings_at("tokenizer.ggml.tokens", [7, 2]) == {7: "t7", 2: "t2"}
    assert G.read_file(p).special_tokens == {7: "t7", 3: "t3"}          # end of text and padding


def test_sampling_from_gguf_maps_names_and_clamps_top_k(tmp_path):
    meta = qwen4_meta(**{"general.sampling.temp": 0.6, "general.sampling.top_k": 100, "general.sampling.top_p": 0.95,
                         "general.sampling.min_p": 0.0, "general.sampling.penalty_repeat": 1.05, "general.sampling.penalty_last_n": -1,
                         "general.sampling.xtc_probability": 0.5, "general.sampling.sequence": "kpt"})
    p = write_gguf(tmp_path / "s.gguf", meta, types={"general.sampling.penalty_last_n": I32})
    info = G.read_file(p)
    assert info.sampling == {"temperature": 0.6, "top_k": 64, "top_p": 0.95, "min_p": 0.0, "repetition_penalty": 1.05}
    assert info.sampling_raw["general.sampling.xtc_probability"] == pytest.approx(0.5)
    assert info.sampling_raw["general.sampling.sequence"] == "kpt"


def test_clean_sampling_drops_what_the_server_refuses():
    assert G.clean_sampling({"top_k": 0, "top_p": 1.5, "temperature": -1, "repetition_penalty": 0, "penalty_last_n": 64}) == {"penalty_last_n": 64}
    assert G.clean_sampling({"top_k": 20, "top_p": 0.8, "presence_penalty": 1.5}) == {"top_k": 20, "top_p": 0.8, "presence_penalty": 1.5}


def test_mmproj_mtp_ple_and_invalid_files_are_told_apart(tmp_path):
    mm = write_gguf(tmp_path / "vision.gguf", {"general.architecture": "clip", "clip.has_vision_encoder": True, "clip.projector_type": "qwen3vl_merger",
                                              "general.file_type": 32}, [("v.patch_embd.weight", (16, 16), 30)])
    mtp = write_gguf(tmp_path / "MTP" / "mtp-x-Q8_0.gguf", qwen4_meta(), [("blk.40.nextn.eh_proj.weight", (4096, 2048), 8), ("token_embd.weight", (2048, 64), 8)])
    ple = write_gguf(tmp_path / "ple.gguf", {"general.architecture": "qwen4exp"}, [("per_layer_token_embd.weight", (64, 32), 20)])
    bad = tmp_path / "broken.gguf"
    bad.write_bytes(b"NOTAGGUF" + b"\0" * 40)
    assert G.read_file(mm).kind == "mmproj" and G.read_file(mm).clip["projector"] == "qwen3vl_merger"
    assert G.read_file(mm).quant == "BF16"
    assert G.read_file(mtp).kind == "mtp"
    assert G.read_file(ple).kind == "ple"
    got = G.read_file(bad)
    assert got.kind == "invalid" and "not a GGUF" in got.error


def test_cut_short_header_is_invalid_not_a_crash(tmp_path):
    p = write_gguf(tmp_path / "a.gguf", qwen4_meta())
    data = p.read_bytes()
    p.write_bytes(data[:200])
    info = G.read_file(p)
    assert info.kind == "invalid" and ("ends early" in info.error or "do not fit" in info.error)


@pytest.mark.parametrize("name,quant", [("Qwen4-35B-A3B-Uncensored-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL"),
                                        ("model.IQ4_XS.gguf", "IQ4_XS"), ("mmproj-BF16.gguf", "BF16"), ("x-Q8_0.gguf", "Q8_0"),
                                        ("plain.gguf", None)])
def test_quant_from_name(name, quant):
    assert G.quant_from_name(name) == quant


# ------------------------------------------------------------------------------------------------ a folder
def test_scan_groups_split_shards_and_matches_side_files(tmp_path):
    root = tmp_path / "models"
    d = root / "Qwen4-35B-A3B-Uncensored-GGUF"
    s1 = qwen4_meta(**{"split.no": 0, "split.count": 2})
    write_gguf(d / "Qwen4-35B-A3B-Uncensored-UD-Q4_K_XL-00001-of-00002.gguf", s1, TRUNK_TENSORS[:5], types={"split.no": 4})
    s2 = {"general.architecture": "qwen4exp", "split.no": 1, "split.count": 2}
    write_gguf(d / "Qwen4-35B-A3B-Uncensored-UD-Q4_K_XL-00002-of-00002.gguf", s2, [("per_layer_token_embd.weight", (64, 32), 20)])
    write_gguf(d / "mmproj-F16.gguf", {"general.architecture": "clip", "clip.has_vision_encoder": True, "general.file_type": 1}, [("v.a", (16, 16), 1)])
    write_gguf(d / "mmproj-BF16.gguf", {"general.architecture": "clip", "clip.has_vision_encoder": True, "general.file_type": 32}, [("v.a", (16, 16), 30)])
    (d / "generation_config.json").write_text(json.dumps({"temperature": 0.7, "top_p": 0.8, "top_k": 20, "do_sample": True}))
    res = G.scan(root)
    assert len(res.models) == 1, res
    m = res.models[0]
    assert m.supported, m.reason
    assert m.quant == "UD-Q4_K_XL" and len(m.files) == 2 and not m.missing
    assert m.ple_file.name.endswith("00002-of-00002.gguf")
    assert m.has_mtp_block
    assert [x.path.name for x in m.mmproj] == ["mmproj-BF16.gguf", "mmproj-F16.gguf"]
    assert m.sampling() == {"temperature": 0.7, "top_p": 0.8, "top_k": 20}            # the GGUF says nothing: generation_config.json
    assert m.sampling_source() == "generation_config.json beside the model"
    assert m.chat_template == TEMPLATE and m.context_length == 262144


def test_scan_reports_a_missing_shard(tmp_path):
    root = tmp_path / "models"
    write_gguf(root / "x-Q4_K_M-00001-of-00003.gguf", qwen4_meta(**{"split.no": 0, "split.count": 3}), TRUNK_TENSORS[:3], types={"split.no": 4})
    res = G.scan(root)
    m = res.models[0]
    assert not m.supported and "2 of 3 parts are missing" in m.reason


def test_scan_says_why_another_model_cannot_run(tmp_path):
    root = tmp_path / "models"
    write_gguf(root / "llama-Q4_K_M.gguf", {"general.architecture": "llama", "llama.block_count": 32}, [("token_embd.weight", (64, 64), 0)])
    write_gguf(root / "flash-Q4_K_M.gguf", qwen4_meta(**{"qwen4exp.block_count": 49, "qwen4exp.expert_count": 512, "general.name": "Flash"}), TRUNK_TENSORS)
    res = G.scan(root)
    reasons = {m.title: m.reason for m in res.models}
    assert not any(m.supported for m in res.models)
    assert "qwen4exp" in reasons["llama-Q4_K_M"]
    assert "Qwen3.8-Flash-Next" in reasons["Flash"]


def test_scan_needs_the_ple_table(tmp_path):
    root = tmp_path / "models"
    write_gguf(root / "q-Q4_K_M.gguf", qwen4_meta(), TRUNK_TENSORS[:3])
    m = G.scan(root).models[0]
    assert not m.supported and "PLE" in m.reason


def test_scan_of_a_missing_folder_says_so(tmp_path):
    res = G.scan(tmp_path / "nope")
    assert not res.models and "does not exist" in res.problems[0]


def test_scan_skips_hidden_and_cache_folders(tmp_path):
    root = tmp_path / "models"
    write_gguf(root / ".zipwinner" / "trunk.gguf", qwen4_meta(), TRUNK_TENSORS)
    write_gguf(root / ".hidden" / "a.gguf", qwen4_meta(), TRUNK_TENSORS)
    assert G.scan(root).models == []


def test_gguf_sampling_wins_over_generation_config(tmp_path):
    root = tmp_path / "models"
    write_gguf(root / "q-Q4_K_M.gguf", qwen4_meta(**{"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95}), TRUNK_TENSORS)
    (root / "generation_config.json").write_text(json.dumps({"temperature": 0.7, "top_k": 20}))
    m = G.scan(root).models[0]
    assert m.sampling() == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert m.sampling_source().startswith("GGUF")


def test_human_bytes():
    assert G.human_bytes(24_719_106_144) == "24.7 GB"
    assert G.human_bytes(512) == "512 B"
    assert G.human_bytes(None) == "?"

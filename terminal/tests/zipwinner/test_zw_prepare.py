"""zipwinner/trunk.py, zipwinner/mtp_build.py and zipwinner/prepare.py on small synthetic GGUFs (no GPU, no download, no engine).

The trunk view and the draft runtime are written from TWO shards and compared with what Strata's own tools write from one
file: the same tensors, byte for byte. prepare() runs with the engine and the long tools replaced, to check the order of the
steps, what is skipped the second time, the chat template it puts in place, and the run config it writes.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from zipwinner import gguf_scan as G
from zipwinner import mtp_build as MB
from zipwinner import plan as P
from zipwinner import prepare as PR
from zipwinner import settings as S
from zipwinner import trunk as T

from test_zw_gguf_scan import TEMPLATE, TRUNK_TENSORS, qwen4_meta, write_gguf  # noqa: E402
from test_zw_settings_plan import two_rx6800  # noqa: E402

TERMINAL = Path(__file__).resolve().parents[2]
gguf = T._gguf()


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SPLIT_FIX = _load("zw_fix_split", TERMINAL / "tools" / "test_qwen4_split_gguf.py")
MTP_FIX = _load("zw_fix_mtp", TERMINAL / "tools" / "test_qwen4_mtp_rt.py")


@pytest.fixture(autouse=True)
def _own_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))


def reshard(src: Path, first: Path, second: Path, in_first) -> None:
    """Write `src` again as two shards: the metadata and the tensors `in_first(name)` picks in `first`, the rest in `second`
    (with split.* keys, as llama.cpp's gguf-split does)."""
    r = gguf.GGUFReader(str(src))
    meta = [(k, f) for k, f in r.fields.items() if not k.startswith("GGUF.") and k != "general.architecture"]
    for path, pick, with_meta, no in ((first, True, True, 0), (second, False, False, 1)):
        w = gguf.GGUFWriter(str(path), arch="qwen4exp")
        if with_meta:
            for k, f in meta:
                w.add_key_value(k, f.contents(), gguf.GGUFValueType(f.types[0]), gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None)
        w.add_key_value("split.no", no, gguf.GGUFValueType.UINT16)
        w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT16)
        for t in r.tensors:
            if bool(in_first(t.name)) == pick:
                w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    del r
    gc.collect()


# ------------------------------------------------------------------------------------------------ the trunk view
def test_trunk_from_two_shards_matches_the_tool_byte_for_byte(tmp_path):
    one = tmp_path / "one.gguf"
    vals = SPLIT_FIX.write_fixture(one)
    a, b = tmp_path / "m-00001-of-00002.gguf", tmp_path / "m-00002-of-00002.gguf"
    reshard(one, a, b, lambda name: "qkv_gate" in name or "beta_alpha" in name)   # the rest (and the PLE, blk.2) in shard 2
    seen = []
    info = T.write_trunk([a, b], tmp_path / "trunk.gguf", progress=lambda d, t: seen.append((d, t)))
    assert info["trunk"] == 2 and info["mtp_layers"] == 1 and info["merged_cut"] == 3
    assert seen and seen[-1][0] == seen[-1][1]
    r = gguf.GGUFReader(str(tmp_path / "trunk.gguf"))
    meta = {k: f.contents() for k, f in r.fields.items()}
    assert meta["qwen4exp.block_count"] == 2 and "qwen4exp.nextn_predict_layers" not in meta
    assert list(meta["qwen4exp.attention.compress_ratios"]) == [0, 4]
    assert not [k for k in meta if k.startswith("split.")]
    t = {x.name: x for x in r.tensors}
    assert "blk.2.mtp.weight" not in t and "per_layer_token_embd.weight" not in t and "blk.0.attn_qkv_gate.weight" not in t
    qkv = vals["blk.0.attn_qkv_gate.weight"]
    np.testing.assert_array_equal(np.asarray(t["blk.0.attn_qkv.weight"].data), qkv[:SPLIT_FIX.QKV])
    np.testing.assert_array_equal(np.asarray(t["blk.0.attn_gate.weight"].data), qkv[SPLIT_FIX.QKV:])
    hc = vals["blk.0.hc_attn_down_inject.weight"]                                  # from shard 2
    np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_inject.weight"].data), hc[SPLIT_FIX.LR:])
    np.testing.assert_array_equal(np.asarray(t["blk.0.plain.weight"].data), vals["blk.0.plain.weight"])
    del t, r
    gc.collect()


def test_trunk_stopped_leaves_no_file_and_refuses_other_models(tmp_path):
    one = tmp_path / "one.gguf"
    SPLIT_FIX.write_fixture(one)
    out = tmp_path / "trunk.gguf"
    with pytest.raises(T.Cancelled):
        T.write_trunk([one], out, cancel=lambda: True)
    assert not out.exists() and not out.with_name(out.name + ".part").exists()
    other = tmp_path / "llama.gguf"
    w = gguf.GGUFWriter(str(other), arch="llama")
    w.add_tensor("x", np.zeros((2, 2), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(ValueError, match="not a qwen4exp model"):
        T.write_trunk([other], out)
    gc.collect()


# ------------------------------------------------------------------------------------------------ the draft layer
def test_draft_runtime_from_two_shards_equals_the_one_file_build(tmp_path):
    one = tmp_path / "one.gguf"
    MTP_FIX.write_synthetic_qwen4_mtp(one)
    a, b = tmp_path / "m-00001-of-00002.gguf", tmp_path / "m-00002-of-00002.gguf"
    reshard(one, a, b, lambda name: "attn" in name)                            # the experts and the rest in shard 2
    whole = MTP_FIX.MTP_RT.build_mtp_rt(one, tmp_path / "rt-one", experts_fmt="native")
    info = MB.build([a, b], tmp_path / "rt-two")
    assert info["format"] == "native"                                         # Q8_0 experts are read as they are
    assert info["dense_tensors"] == whole["dense_tensors"]
    for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt"):
        assert (tmp_path / "rt-two" / name).read_bytes() == (tmp_path / "rt-one" / name).read_bytes(), name
    assert not (tmp_path / "rt-two.part").exists()
    gc.collect()


def test_draft_experts_of_a_type_the_kernels_do_not_take_become_q8_0():
    from types import SimpleNamespace as NS

    def shards(gate, up, down):
        meta = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
        ts = [NS(name=f"blk.40.ffn_{r}_exps.weight", tensor_type=t) for r, t in (("gate", gate), ("up", up), ("down", down))]
        return NS(meta=lambda: meta, tensors=ts)
    assert MB.experts_format(shards(12, 12, 14)) == "native"                  # Q4_K gate/up, Q6_K down
    assert MB.experts_format(shards(8, 8, 8)) == "native"                     # Q8_0
    assert MB.experts_format(shards(12, 13, 14)) == "q8_0"                    # gate and up differ
    assert MB.experts_format(shards(1, 1, 1)) == "q8_0"                       # F16: not an expert kernel type
    assert MB.experts_format(shards(30, 30, 30)) == "q8_0"                    # BF16


# ------------------------------------------------------------------------------------------------ the chat template
def model_in(tmp_path, **meta) -> G.Model:
    root = tmp_path / "models"
    write_gguf(root / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", qwen4_meta(**meta), TRUNK_TENSORS)
    write_gguf(root / "mmproj-BF16.gguf", {"general.architecture": "clip", "clip.has_vision_encoder": True}, [("v.a", (16, 16), 30)])
    return G.scan(root).models[0]


def test_template_is_the_ggufs_own_a_named_one_or_a_file(tmp_path):
    named = "{{ 'tools' }}"
    m = model_in(tmp_path, **{"tokenizer.chat_template.tool_use": named})
    paths = P.paths_for(m, tmp_path / "models")
    events = []
    PR.apply_template(paths, m, S.Settings(), events.append)
    live = paths.tokenizer / "chat_template.jinja"
    assert live.read_text() == TEMPLATE and (paths.tokenizer / PR.GGUF_TEMPLATE_COPY).read_text() == TEMPLATE
    assert "the GGUF's own" in events[-1].text
    PR.apply_template(paths, m, S.Settings(chat_template="name:tool_use"), events.append)
    assert live.read_text() == named
    mine = tmp_path / "mine.jinja"
    mine.write_text("{{ 'mine' }}")
    PR.apply_template(paths, m, S.Settings(chat_template=str(mine)), events.append)
    assert live.read_text() == "{{ 'mine' }}"
    events.clear()
    PR.apply_template(paths, m, S.Settings(chat_template=str(tmp_path / "gone.jinja")), events.append)
    assert live.read_text() == TEMPLATE and events[0].level == "warn"           # a missing file: back to the GGUF's own


def test_a_gguf_without_a_template_gets_qwen4s_published_one(tmp_path):
    m = model_in(tmp_path, **{"tokenizer.chat_template": None})
    paths = P.paths_for(m, tmp_path / "models")
    events = []
    PR.apply_template(paths, m, S.Settings(), events.append)
    assert (paths.tokenizer / "chat_template.jinja").read_text() == PR.FALLBACK_TEMPLATE.read_text()
    assert any(e.level == "warn" for e in events)


# ------------------------------------------------------------------------------------------------ prepare(), end to end
class FakeTools:
    """run_tool stand-in: writes what each long tool would write, and counts the calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, cmd, step, emit, cancel, cwd=None):
        self.calls.append(step)
        cmd = [str(c) for c in cmd]
        out = Path(cmd[cmd.index("--out") + 1])
        if step == "trunk":
            out.write_bytes(b"GGUF-trunk")
            emit(PR.Event(step, pct=50.0))
        elif step == "pack":
            (out / "tokenizer").mkdir(parents=True, exist_ok=True)
            (out / "native_experts.txt").write_text("x")
            (out / "tokenizer" / "vocab.json").write_text("{}")
        elif step == "draft":
            out.mkdir(parents=True, exist_ok=True)
            (out / "dense.bin").write_bytes(b"d")
        return []


def test_prepare_runs_every_step_once_and_writes_the_run_config(tmp_path, monkeypatch):
    m = model_in(tmp_path)
    s = S.Settings()
    plan = P.make_plan(m, two_rx6800(), s, models_dir=tmp_path / "models")
    exe = tmp_path / "engine" / "strata"
    exe.parent.mkdir()
    exe.write_text("")
    (exe.parent / "strata-vision").write_text("")
    tools = FakeTools()
    monkeypatch.setattr(PR, "ensure_engine", lambda emit, cancel=None: exe)
    monkeypatch.setattr(PR, "run_tool", tools)
    events = []
    got = PR.prepare(plan, s, two_rx6800(), models_dir=tmp_path / "models", emit=events.append)
    assert tools.calls == ["trunk", "pack", "draft"]
    assert [e.step for e in events if e.level == "ok"][:4] == ["disk", "engine", "trunk", "pack"]
    cfg = json.loads(got.config_path.read_text())
    assert cfg == got.config and cfg["exe"] == "component:strata-q4-lite"
    assert cfg["lmstudio_api"] == {"arch": "qwen4exp", "quantization": "Q4_K_M", "max_context_length": 262144, "format": "gguf"}
    assert cfg["vision"]["exe"].endswith("strata-vision") and cfg["qwen4_mtp"].endswith("mtp-rt")
    assert cfg["log"].endswith(f"engine-{m.key}.log")
    paths = P.paths_for(m, tmp_path / "models")
    assert (paths.tokenizer / "chat_template.jinja").read_text() == TEMPLATE and paths.profile.is_file()
    stamp = json.loads(paths.stamp.read_text())
    assert stamp["trunk_for"] and stamp["pack_for"] and stamp["draft"]["source"] == "in-file" and stamp["template_sha256"]
    # the second start skips what is there and still fits the model's files
    tools.calls.clear()
    PR.prepare(plan, s, two_rx6800(), models_dir=tmp_path / "models")
    assert tools.calls == []
    # a changed model file: the trunk and the pack are written again
    f = Path(m.files[0])
    f.write_bytes(f.read_bytes())
    import os
    os.utime(f, ns=(1, 1))
    PR.prepare(plan, s, two_rx6800(), models_dir=tmp_path / "models")
    assert tools.calls == ["trunk", "pack", "draft"]


def test_prepare_stops_when_asked_and_reports_blockers(tmp_path, monkeypatch):
    m = model_in(tmp_path)
    plan = P.make_plan(m, two_rx6800(), S.Settings(), models_dir=tmp_path / "models")
    monkeypatch.setattr(PR, "ensure_engine", lambda emit, cancel=None: pytest.fail("the engine step ran after the stop"))
    stop = threading.Event()
    stop.set()
    with pytest.raises(PR.Stopped):
        PR.prepare(plan, S.Settings(), two_rx6800(), models_dir=tmp_path / "models", cancel=stop)
    plan.blockers.append("no card")
    with pytest.raises(PR.PrepareError, match="no card"):
        PR.prepare(plan, S.Settings(), two_rx6800(), models_dir=tmp_path / "models")


def test_a_draft_that_cannot_be_built_is_a_warning_not_a_failure(tmp_path, monkeypatch):
    m = model_in(tmp_path)
    plan = P.make_plan(m, two_rx6800(), S.Settings(), models_dir=tmp_path / "models")
    tools = FakeTools()

    def failing(cmd, step, emit, cancel, cwd=None):
        if step == "draft":
            raise PR.PrepareError("mtp_build failed")
        return tools(cmd, step, emit, cancel)
    monkeypatch.setattr(PR, "ensure_engine", lambda emit, cancel=None: tmp_path / "strata")
    monkeypatch.setattr(PR, "run_tool", failing)
    got = PR.prepare(plan, S.Settings(), two_rx6800(), models_dir=tmp_path / "models")
    assert any("MTP is off" in w for w in got.warnings)
    assert any("no picture reader" in w for w in got.warnings)                # no strata-vision beside the engine


# ------------------------------------------------------------------------------------------------ run_tool
def test_run_tool_reads_progress_lines_and_reports_a_failure(tmp_path):
    script = tmp_path / "tool.py"
    script.write_text("import sys\nprint('progress 1 4', flush=True)\nprint('hello', flush=True)\nprint('progress 4 4', flush=True)\n"
                      "sys.exit(int(sys.argv[1]))\n")
    events = []
    assert PR.run_tool([sys.executable, str(script), "0"], "trunk", events.append, None) == ["hello"]
    assert [e.pct for e in events if e.pct is not None] == [25.0, 100.0]
    with pytest.raises(PR.PrepareError, match="tool.py failed .exit 3.: hello"):
        PR.run_tool([sys.executable, str(script), "3"], "trunk", events.append, None)


def test_run_tool_is_stopped_by_cancel(tmp_path):
    script = tmp_path / "slow.py"
    script.write_text("import time\nprint('started', flush=True)\ntime.sleep(60)\n")
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    with pytest.raises(PR.Stopped):
        PR.run_tool([sys.executable, str(script)], "pack", lambda e: None, stop)

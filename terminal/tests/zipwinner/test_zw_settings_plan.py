"""zipwinner/settings.py (the file that survives restarts, themes) and zipwinner/plan.py (cards, context, switches, run config)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from zipwinner import gguf_scan as G
from zipwinner import hardware as H
from zipwinner import plan as P
from zipwinner import settings as S

from test_zw_gguf_scan import TRUNK_TENSORS, qwen4_meta, write_gguf   # noqa: E402  (the synthetic files)


@pytest.fixture(autouse=True)
def _own_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("ZIPWINNER_CONFIG", raising=False)


# ------------------------------------------------------------------------------------------------ settings
def test_settings_round_trip_and_bad_values_fall_back(tmp_path):
    s = S.Settings()
    assert S.update(s, context=65536, kv="q4_0", temperature=0.6, top_k=20, gpus="0,1", theme="radeon") == []
    path = S.save(s)
    assert path == tmp_path / "cfg" / "zipwinner" / "settings.json"
    again = S.load()
    assert (again.context, again.kv, again.temperature, again.top_k, again.gpus, again.theme) == (65536, "q4_0", 0.6, 20, "0,1", "radeon")
    path.write_text(json.dumps({"port": "eighty", "kv": "fp4", "top_k": 100, "context": 32768, "unknown": 1}))
    s2 = S.load()
    assert s2.port == 8080 and s2.kv == "int8" and s2.top_k is None and s2.context == 32768
    assert len(s2.problems) == 3


def test_broken_settings_file_is_kept_aside(tmp_path):
    p = S.settings_path()
    p.parent.mkdir(parents=True)
    p.write_text("{not json")
    s = S.load()
    assert s.port == 8080 and "not valid JSON" in s.problems[0]
    assert p.with_name("settings.json.bad").is_file()


def test_update_refuses_what_the_file_would_refuse():
    s = S.Settings()
    assert S.update(s, top_p=1.5) and s.top_p is None
    assert S.update(s, layer_split="20,x") and s.layer_split == "auto"
    assert S.update(s, nope=1) == ["nope: no such setting"]
    assert S.update(s, prefill_chunk=100) and s.prefill_chunk == 0
    assert S.update(s, top_p=None) == []


def test_gpu_list_and_env_pairs():
    s = S.Settings(gpus="1", extra_env="STRATA_SH_STREAM=1 bad-name=2 HSA_X=a=b")
    assert s.gpu_list([0, 1]) == [1]
    assert S.Settings(gpus="7").gpu_list([0, 1]) == [0, 1]
    assert s.env_pairs() == {"STRATA_SH_STREAM": "1", "HSA_X": "a=b"}


def test_themes_save_load_delete():
    with pytest.raises(ValueError):
        S.save_theme("Bad Name", {"primary": "#fff"})
    with pytest.raises(ValueError):
        S.save_theme("mine", {"primary": "red"})
    S.save_theme("mine", {"primary": "#FF0000", "background": "#000", "dark": True})
    assert S.user_themes() == {"mine": {"dark": True, "primary": "#ff0000", "background": "#000"}}
    assert S.delete_theme("mine") and S.user_themes() == {}
    for name, theme in S.BUILTIN_THEMES.items():
        assert S.clean_theme(theme)[1] is None, name


# ------------------------------------------------------------------------------------------------ plan
def two_rx6800(display0=True):
    m = H.Machine(os_name="Linux Mint 22 (MATE)", cpu_name="AMD Ryzen 5 3600 6-Core Processor", cpu_cores=6, cpu_threads=12, ram_gib=62.8,
                  ram_free_gib=58.0)
    m.cards = [H.Card(0, "amd", "Radeon RX 6800", "gfx1030", 15.98, display=display0), H.Card(1, "amd", "Radeon RX 6800", "gfx1030", 15.98, display=False)]
    return m


def model_in(tmp_path, **meta):
    root = tmp_path / "models"
    write_gguf(root / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", qwen4_meta(**meta), TRUNK_TENSORS)
    write_gguf(root / "mmproj-BF16.gguf", {"general.architecture": "clip", "clip.has_vision_encoder": True}, [("v.a", (16, 16), 30)])
    return G.scan(root).models[0]


def test_plan_for_two_rx6800_single_stream(tmp_path):
    m = model_in(tmp_path)
    plan = P.make_plan(m, two_rx6800(), S.Settings())
    assert plan.ready, plan.blockers
    assert [c.index for c in plan.cards] == [0, 1]
    assert plan.slots == 1 and plan.prefill == 2048 and plan.kv == "int8"
    assert plan.context == 262144 and plan.context_auto                       # the tiny synthetic trunk fits any context
    assert plan.env == {"STRATA_SPLIT_OVERLAP": "1", "STRATA_HC_PERSIST": "1"}
    assert plan.mtp == "on" and plan.mtp_source == "in-file"
    assert plan.mmproj.name == "mmproj-BF16.gguf" and plan.vision_device == "cpu"
    assert plan.reserve_mib == 512 + P.DISPLAY_EXTRA_MIB and plan.reserve_later_mib is None
    assert any(line.startswith("Cards: GPU 0") for line in P.describe(plan))


def test_plan_multi_profile_and_pipeline_switch(tmp_path):
    m = model_in(tmp_path)
    s = S.Settings(profile="multi", parallel=4, pipeline_windows=True, context=131072)
    plan = P.make_plan(m, two_rx6800(), s)
    assert plan.slots == 4 and plan.per_request_context == 32768
    assert plan.env.get("STRATA_PIPED_CONCURRENT") == "1"
    assert "--pipeline-windows" not in plan.extra_args                        # off with request slots (docs/MULTI_GPU.md)
    single = P.make_plan(m, two_rx6800(), S.Settings(pipeline_windows=True))
    assert single.extra_args == ["--pipeline-windows", "2"] and "STRATA_SPLIT_OVERLAP" not in single.env


def test_auto_context_shrinks_to_keep_the_weights_on_the_cards(tmp_path, monkeypatch):
    m = model_in(tmp_path)
    monkeypatch.setattr(G.Model, "trunk_bytes", property(lambda self: int(24.1 * (1 << 30))))
    plan = P.make_plan(m, two_rx6800(), S.Settings())
    assert plan.context_auto and plan.context < 262144 and plan.fits
    assert plan.vram_need_gib <= plan.vram_total_gib


def test_plan_blocks_an_unsupported_model_and_missing_cards(tmp_path):
    root = tmp_path / "models"
    write_gguf(root / "llama-Q4_K_M.gguf", {"general.architecture": "llama"}, [("token_embd.weight", (64, 64), 0)])
    m = G.scan(root).models[0]
    machine = H.Machine()
    machine.problems = ["no AMD or NVIDIA graphics card was found: the engine needs one"]
    plan = P.make_plan(m, machine, S.Settings())
    assert not plan.ready and len(plan.blockers) >= 2


def test_sampling_from_the_gguf_with_user_overrides(tmp_path):
    m = model_in(tmp_path, **{"general.sampling.temp": 0.6, "general.sampling.top_k": 20, "general.sampling.top_p": 0.95})
    plan = P.make_plan(m, two_rx6800(), S.Settings(temperature=0.8))
    assert plan.sampling == {"temperature": 0.8, "top_k": 20, "top_p": 0.95}
    assert plan.sampling_source.startswith("GGUF") and plan.sampling_source.endswith("your settings")


def test_run_config_has_what_serve_needs(tmp_path):
    m = model_in(tmp_path)
    plan = P.make_plan(m, two_rx6800(), S.Settings())
    paths = P.paths_for(m, tmp_path / "models")
    paths.mtp_rt.mkdir(parents=True)
    (paths.mtp_rt / "dense.bin").write_bytes(b"x")
    cfg = P.run_config(plan, paths, S.Settings(), engine_ref="component:strata-q4-lite", lib_dirs=[], vision_exe=Path("/e/strata-vision"),
                       log=tmp_path / "e.log", machine=two_rx6800(), vision_threads=6)
    args = cfg["args"]
    assert cfg["arch"] == "qwen4exp_q4_lite" and cfg["qwen4_build"] == "UD-Q4_K_XL" and cfg["backend"] == "hip"
    assert cfg["gpu"] == [0, 1] and cfg["layer_split"] == "auto"
    assert cfg["host"] == "0.0.0.0" and cfg["port"] == 8080 and cfg["api_key"] == "none"
    assert cfg["qwen4_mtp"] == str(paths.mtp_rt) and cfg["qwen4_mtp_spec"] == 3 and cfg["qwen4_mtp_mode"] == "on"
    assert cfg["vision"]["mmproj"].endswith("mmproj-BF16.gguf") and cfg["vision"]["gpu"] is False and cfg["vision"]["threads"] == 6
    assert args[args.index("--prefill") + 1] == "2048" and args[args.index("--kv") + 1] == "int8"
    assert args[args.index("--vram-reserve-mib") + 1] == str(512 + P.DISPLAY_EXTRA_MIB)
    assert args[args.index("--native") + 1] == str(paths.trunk)
    assert args[args.index("--ple-gguf") + 1] == str(m.ple_file)
    assert "--vision" in args and "--mtp" not in args                         # serve adds the drafter from qwen4_mtp at the start
    assert cfg["model_name"] == "qwen4-35b-a3b-uncensored-q4_k_m"
    assert cfg["api_monitor"] is True and cfg["api_monitor_local"] is True


def test_api_key_when_asked(tmp_path):
    m = model_in(tmp_path)
    s = S.Settings(require_api_key=True, api_key="zw-abc")
    plan = P.make_plan(m, two_rx6800(), s)
    cfg = P.run_config(plan, P.paths_for(m, tmp_path), s, engine_ref="x", lib_dirs=[], vision_exe=None, log=tmp_path / "l")
    assert cfg["api_key"] == "zw-abc" and "vision" not in cfg


def test_draft_layer_source_follows_the_setting(tmp_path):
    m = model_in(tmp_path)                                                     # has the in-file block, no sidecar
    auto = P.make_plan(m, two_rx6800(), S.Settings())
    assert auto.mtp_source == "in-file" and any("the model's own block" in x for x in P.describe(auto))
    base = P.make_plan(m, two_rx6800(), S.Settings(mtp_source="qwen-base"))
    assert base.mtp_source == "qwen-base" and any("Qwen's own" in n for n in base.notes)
    side = P.make_plan(m, two_rx6800(), S.Settings(mtp_source="sidecar"))       # asked for a file that is not there
    assert side.mtp_source == "in-file" and any("does not have" in w for w in side.warnings)
    off = P.make_plan(m, two_rx6800(), S.Settings(mtp="off", mtp_source="qwen-base"))
    assert off.mtp_source is None and not off.notes
    s = S.Settings()
    assert S.update(s, mtp_source="nowhere") and s.mtp_source == "auto"

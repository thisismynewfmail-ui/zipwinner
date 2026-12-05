"""zipwinner/app.py, the screen, driven headless with Textual's pilot: a synthetic model folder and two fake RX 6800 cards
(no GPU, no engine, no server)."""
from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("textual")

from textual.widgets import DataTable, Input, Select, Static, Switch  # noqa: E402

from zipwinner import app as A  # noqa: E402
from zipwinner import runner as R  # noqa: E402
from zipwinner import settings as S  # noqa: E402

from test_zw_gguf_scan import TRUNK_TENSORS, qwen4_meta, write_gguf  # noqa: E402
from test_zw_settings_plan import two_rx6800  # noqa: E402


@pytest.fixture(autouse=True)
def _own_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("ZIPWINNER_CONFIG", raising=False)
    root = tmp_path / "models"
    write_gguf(root / "Qwen4-35B-A3B-Uncensored-GGUF" / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
               qwen4_meta(**{"general.sampling.temp": 0.6, "general.sampling.top_k": 20}), TRUNK_TENSORS)
    write_gguf(root / "Qwen4-35B-A3B-Uncensored-GGUF" / "mmproj-BF16.gguf", {"general.architecture": "clip", "clip.has_vision_encoder": True},
               [("v.a", (16, 16), 30)])
    monkeypatch.setenv("ZIPWINNER_MODELS", str(root))
    monkeypatch.setattr(A.H, "lan_addresses", lambda: ["192.168.1.50"])


def text(app, sel: str) -> str:
    w = app.query_one(sel, Static)
    r = w.render()
    return str(getattr(r, "plain", r))


def run(case, size=(160, 50)):
    async def go():
        app = A.ZipWinnerApp(machine=two_rx6800())
        async with app.run_test(size=size) as pilot:
            for _ in range(40):                                   # the scan runs in a thread
                await pilot.pause(0.05)
                if app.model is not None:
                    break
            out = await case(app, pilot)
            app.quit_event.set()
            return out
    return asyncio.run(go())


def test_opens_with_the_model_its_plan_and_the_endpoint():
    async def case(app, pilot):
        assert app.model is not None and app.model.supported, app.model and app.model.reason
        table = app.query_one("#models-table", DataTable)
        assert table.row_count == 1
        row = [str(c) for c in table.get_row_at(0)]
        assert row[1] == "Q4_K_M" and row[3] == "256K" and row[4] == "mmproj-BF16.gguf" and row[6] == "ready"
        info = text(app, "#model-info")
        assert "Chat template: from the GGUF" in info and "temperature 0.6" in info and "top_k 20" in info
        assert "mmproj-BF16.gguf" in info
        plan = text(app, "#plan-text")
        assert "Launch plan" in plan and "GPU 0" in plan and "http://192.168.1.50:8080/v1" in plan
        assert "200 tokens per second" in plan
        state = text(app, "#st-state")
        assert "OFFLINE" in state and "Qwen4" in state
        assert "http://192.168.1.50:8080/v1" in text(app, "#st-endpoint")
        assert S.load().model == app.model.key                       # the choice is remembered
    run(case)


def test_settings_are_saved_and_bad_numbers_are_refused():
    async def case(app, pilot):
        app.query_one("#tabs").active = "tab-settings"
        await pilot.pause(0.1)
        app.query_one("#f-port", Input).value = "8091"
        app.query_one("#f-temperature", Input).value = "0.7"
        app.query_one("#f-context", Select).value = 65536
        app.query_one("#f-hc_persist", Switch).value = False
        app.action_save_settings()
        await pilot.pause(0.1)
        saved = json.loads(S.settings_path().read_text())
        assert (saved["port"], saved["temperature"], saved["context"], saved["hc_persist"]) == (8091, 0.7, 65536, False)
        assert app.plan.context == 65536 and "STRATA_HC_PERSIST" not in app.plan.env
        assert "http://192.168.1.50:8091/v1" in text(app, "#plan-text")
        app.query_one("#f-port", Input).value = "eighty"
        app.query_one("#f-top_p", Input).value = "1.5"
        app.action_save_settings()
        await pilot.pause(0.1)
        problems = text(app, "#settings-problems")
        assert "not a number" in problems and "top_p" in problems
        again = S.load()
        assert again.port == 8091 and again.top_p is None
        assert app.query_one("#f-port", Input).value == "8091"     # the form shows what was kept
    run(case)


def test_themes_switch_save_and_come_back():
    async def case(app, pilot):
        assert app.theme == "zipwinner"
        await pilot.press("t")
        await pilot.pause(0.1)
        assert app.theme == "zipwinner-light" and S.load().theme == "zipwinner-light"
        app.query_one("#theme-name", Input).value = "mine"
        app.query_one("#theme-primary", Input).value = "#123456"
        app.query_one("#theme-background", Input).value = "#000000"
        app.query_one("#theme-dark", Switch).value = True
        app._theme_save()
        await pilot.pause(0.1)
        assert app.theme == "mine" and S.user_themes()["mine"]["primary"] == "#123456"
        assert S.load().theme == "mine"
        app.query_one("#theme-primary", Input).value = "blue"
        app._theme_preview()
        await pilot.pause(0.05)
        assert app.theme == "mine"                                  # a bad colour is refused, nothing changes
    run(case)

    async def again(app, pilot):
        assert app.theme == "mine"                                  # a new start keeps it
        assert "mine" in [v for _, v in app.query_one("#theme-select", Select)._options]
    run(again)


def test_side_panel_shows_live_state_speeds_cards_and_the_answer():
    metrics = {
        "live": {"state": "generating", "tok_s": 87.5, "tok_s_mean": 80.2, "generated": 321, "phase": "answering", "running": 1},
        "requests": [{"decode_tok_s": 84.0, "prompt_read": 1200, "prompt_ms": 800, "first_engine_token_s": 0.91, "output_tokens": 512}],
        "totals": {"drafts_offered": 1000, "drafts_accepted": 640, "requests": 3, "output_tokens": 1500},
        "hardware": {"gpus": [{"index": 0, "util": 91, "mem_used": 14 << 30, "mem_total": 16 << 30, "temp": 71},
                              {"index": 1, "util": 88, "mem_used": 13 << 30, "mem_total": 16 << 30, "temp": 69}],
                     "cpu": 22.0, "ram_used": 20 << 30, "ram_total": 64 << 30},
    }
    current = {"id": "r1", "path": "/v1/chat/completions", "output": "Hello there, gardener.", "reasoning": "Think first."}

    async def case(app, pilot):
        snap = R.Snapshot(ok=True, state="generating", metrics=metrics, status={"uptime_s": 12}, current=current)
        app._apply_snapshot(snap)
        app._render_state()
        await pilot.pause(0.05)
        speeds = text(app, "#st-speeds")
        assert "87.5 tok/s now" in speeds and "80.2 mean" in speeds and "321 tokens written" in speeds
        assert "Last answer: 84.0 tok/s, prompt 1500 tok/s, first token 0.91 s, 512 tokens" in speeds
        assert "64% of 1,000 guesses accepted" in speeds
        gpus = text(app, "#st-gpus")
        assert "GPU 0" in gpus and "GPU 1" in gpus and "14.0/16G" in gpus and "91%" in gpus and "RAM 20/64 GiB" in gpus
        assert app.phase == "generating" and "STREAMING" in text(app, "#st-state")
        lines = [str(getattr(x, "text", x)) for x in app.query_one("#st-stream").lines]
        joined = " ".join(lines)
        assert "request r1" in joined and "Hello there, gardener." in joined and "Think first." in joined
        current["output"] += " More."
        app._apply_snapshot(snap)
        await pilot.pause(0.05)
        joined = " ".join(str(getattr(x, "text", x)) for x in app.query_one("#st-stream").lines)
        assert joined.count("Hello there") == 1 and "More." in joined   # only the new part is added
        reading = {"live": {"state": "reading", "prompt_read": 1000, "prompt_total": 4000, "prefill_tok_s_mean": 950}}
        app._apply_snapshot(R.Snapshot(ok=True, state="reading", metrics=reading))
        await pilot.pause(0.05)
        assert app.phase == "reading" and "1,000 of 4,000 tokens" in str(app.query_one("#st-progress-label").render())
        assert "Reading the prompt at 950 tok/s" in text(app, "#st-speeds")
    run(case)


def test_start_without_a_model_or_with_a_blocker_does_nothing():
    async def case(app, pilot):
        app.plan.blockers.append("test: no card")
        app.action_start()
        await pilot.pause(0.05)
        assert app.server is None and app.phase == "offline"
        await pilot.press("b")                                      # the speed test needs a running model
        await pilot.pause(0.05)
        assert not app.bench_running
    run(case)

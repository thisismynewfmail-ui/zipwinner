"""zipwinner/runner.py (the server process, its log, the live reads), zipwinner/bench.py (the speed test) and the `zipwinner`
command, against stand-ins: a small script in place of serve/server.py and a fake OpenAI server (no engine, no GPU)."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from zipwinner import __main__ as CLI
from zipwinner import bench as B
from zipwinner import runner as R
from zipwinner import settings as S

from test_zw_gguf_scan import TRUNK_TENSORS, qwen4_meta, write_gguf  # noqa: E402
from test_zw_settings_plan import two_rx6800  # noqa: E402


@pytest.fixture(autouse=True)
def _own_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("ZIPWINNER_CONFIG", raising=False)


def wait_for(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------------------------------------------ the server process
FAKE_SERVER = """
import signal, sys, time
print('loading the engine ...', flush=True)
print('layer 20/40', flush=True)
print('ready: http://127.0.0.1:' + sys.argv[sys.argv.index('--port') + 1] + '/v1', flush=True)
def bye(*_):
    print('stopping', flush=True)
    sys.exit(0)
signal.signal(signal.SIGINT, bye)
while True:
    time.sleep(0.1)
"""


def test_server_process_starts_reports_ready_and_stops_with_ctrl_c(tmp_path, monkeypatch):
    script = tmp_path / "server.py"
    script.write_text(FAKE_SERVER)
    monkeypatch.setattr(R, "SERVER", script)
    seen = []
    srv = R.ServerProcess(tmp_path / "run.json", host="0.0.0.0", port=18080, log_path=tmp_path / "logs" / "server.log", on_line=seen.append)
    cmd = srv.command()
    assert cmd[cmd.index("--port") + 1] == "18080" and cmd[cmd.index("--host") + 1] == "0.0.0.0" and "--ready-file" in cmd
    srv.start()
    assert wait_for(srv.ready), [x.text for x in srv.tail()]
    assert srv.state == "ready" and srv.uptime_s() is not None
    assert [x.level for x in seen if x.text.startswith("ready:")] == ["ok"]
    srv.stop(wait=10)
    assert srv.state == "stopped" and not srv.running()
    assert wait_for(lambda: any("the server ended" in x.text for x in seen))
    log = (tmp_path / "logs" / "server.log").read_text()
    assert "layer 20/40" in log and "stopping" in log


def test_a_server_that_dies_before_ready_is_failed(tmp_path, monkeypatch):
    script = tmp_path / "server.py"
    script.write_text("import sys\nprint('error: no card', flush=True)\nsys.exit(3)\n")
    monkeypatch.setattr(R, "SERVER", script)
    srv = R.ServerProcess(tmp_path / "run.json", host="127.0.0.1", port=18081, log_path=tmp_path / "server.log")
    srv.start()
    assert wait_for(lambda: srv.state == "failed")
    assert srv.exit_code == 3 and srv.tail()[0].level == "error"


def test_log_tail_follows_new_lines_and_a_new_file(tmp_path):
    p = tmp_path / "engine.log"
    p.write_text("old line\n")
    tail = R.LogTail(p)
    assert tail.read() == []
    with open(p, "a") as f:
        f.write("one\ntwo\nhalf")
    assert tail.read() == ["one", "two"]
    with open(p, "a") as f:
        f.write(" done\n")
    assert tail.read() == ["half done"]
    p.write_text("new\n")                                       # rewritten: read from the start
    assert tail.read() == ["new"]
    assert R.LogTail(tmp_path / "none.log").read() == [] and R.LogTail(None).read() == []


def test_loading_fraction_from_the_engine_lines_and_the_cards():
    assert R.load_fraction(["loading", "layer 10/40"]) == 0.25
    assert R.load_fraction(["experts 3 of 4 loaded"]) == 0.75
    assert R.load_fraction(["loading weights 42%"]) == 0.42
    assert R.load_fraction(["50% of the prompt"]) is None                   # a percentage that is not about loading
    assert R.vram_fraction(10.0, 2.0, 16.0) == 0.5
    assert R.vram_fraction(40.0, 2.0, 16.0) == 0.99 and R.vram_fraction(1.0, 2.0, 16.0) == 0.0
    assert R.vram_fraction(5.0, 1.0, 0.1) is None
    assert R.level_of("Traceback (most recent call last)") == "error" and R.level_of("WARNING: x") == "warn"
    assert R.level_of("ready: http://x") == "ok" and R.level_of("hello") == "info"


# ------------------------------------------------------------------------------------------------ a fake endpoint
class Fake(BaseHTTPRequestHandler):
    calls: list = []
    words = ["Hello", " there", ",", " gardener", "."]

    def log_message(self, *a):
        pass

    def _json(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        Fake.calls.append(("GET", self.path, self.headers.get("Authorization")))
        if self.path == "/metrics":
            return self._json(200, {"live": {"state": "generating", "tok_s": 80.0}, "requests": [], "totals": {}})
        if self.path == "/v1/status":
            return self._json(200, {"uptime_s": 42})
        if self.path == "/api/requests":
            return self._json(200, {"requests": [{"id": "a", "started_at": 1}, {"id": "b", "started_at": 2}]})
        if self.path == "/api/requests?id=b":
            return self._json(200, {"id": "b", "output": "so far"})
        return self._json(404, {"error": "no"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        Fake.calls.append(("POST", self.path, body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        n = min(len(self.words), body.get("max_tokens") or 99)
        for w in self.words[:n]:
            chunk = {"choices": [{"index": 0, "delta": {"content": w}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        tail = {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": n},
                "timings": {"predicted_per_second": 95.5, "prompt_per_second": 1800.0, "draft_n": 10, "draft_n_accepted": 7}}
        self.wfile.write(f"data: {json.dumps(tail)}\n\ndata: [DONE]\n\n".encode())


@pytest.fixture()
def endpoint():
    Fake.calls = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_api_snapshot_reads_metrics_status_and_the_newest_request(endpoint):
    api = R.Api(endpoint, "zw-key")
    snap = api.snapshot()
    assert snap.ok and snap.state == "generating" and snap.status == {"uptime_s": 42}
    assert snap.current == {"id": "b", "output": "so far"}
    assert all(c[2] == "Bearer zw-key" for c in Fake.calls)
    assert R.Api(endpoint, "none").key is None
    down = R.Api(1).snapshot()
    assert not down.ok and down.error


def test_stream_chat_measures_first_token_and_speed(endpoint):
    run = B.stream_chat(f"http://127.0.0.1:{endpoint}", None, "m", [{"role": "user", "content": "hi"}], 64)
    assert run.ok and run.output_tokens == 5 and run.prompt_tokens == 12
    assert run.decode_tok_s == 95.5 and run.prompt_tok_s == 1800.0 and (run.drafts_offered, run.drafts_accepted) == (10, 7)
    assert run.ttft_s is not None and run.wall_tok_s and run.wall_tok_s > 0
    body = Fake.calls[-1][2]
    assert body["stream"] and body["chat_template_kwargs"] == {"enable_thinking": False} and body["stream_options"]["include_usage"]
    bad = B.stream_chat("http://127.0.0.1:1", None, "m", [], 8, timeout=2)
    assert not bad.ok and bad.error


def test_bench_runs_single_prompt_and_several_at_once(endpoint):
    lines = []
    res = B.run_bench(f"http://127.0.0.1:{endpoint}", None, "m", slots=3, rounds=2, max_tokens=64, emit=lines.append)
    assert len(res.single) == 2 and all(r.ok for r in res.single)
    assert res.prompt.ok and len(res.multi) == 3 and res.multi_total_tok_s > 0
    text = "\n".join(res.summary())
    assert "One answer: 95.5 to 95.5 tok/s" in text and "7 of 10 guesses" in text and "3 answers at once" in text
    assert "Prompt reading: 1800 tok/s" in text
    assert json.loads(json.dumps(res.to_json()))["single"][0]["decode_tok_s"] == 95.5
    long_prompt = [c for c in Fake.calls if c[0] == "POST" and c[2]["max_tokens"] == 32][0][2]["messages"][0]["content"]
    assert len(long_prompt) > 15000                                         # about 4,000 tokens


# ------------------------------------------------------------------------------------------------ the command
def model_folder(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "models"
    write_gguf(root / "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", qwen4_meta(), TRUNK_TENSORS)
    write_gguf(root / "mmproj-BF16.gguf", {"general.architecture": "clip", "clip.has_vision_encoder": True}, [("v.a", (16, 16), 30)])
    monkeypatch.setenv("ZIPWINNER_MODELS", str(root))
    return root


def test_command_lists_models_and_shows_the_plan(tmp_path, monkeypatch, capsys):
    model_folder(tmp_path, monkeypatch)
    from zipwinner import hardware as H
    monkeypatch.setattr(H, "detect", lambda **kw: two_rx6800())
    assert CLI.main(["models"]) == 0
    out = capsys.readouterr().out
    assert "Qwen4-35B-A3B-Uncensored" in out and "pictures: mmproj-BF16.gguf" in out and "ready" in out
    assert CLI.main(["plan", "--json"]) == 0
    out = capsys.readouterr().out
    assert "Cards: GPU 0" in out and '"cards": [\n  0,\n  1\n ]' in out.replace("\r", "")
    assert CLI.main(["plan", "no-such-model"]) == 1
    assert CLI.main(["settings"]) == 0
    assert str(S.settings_path()) in capsys.readouterr().out


def test_command_models_dir_is_saved(tmp_path, monkeypatch, capsys):
    root = model_folder(tmp_path, monkeypatch)
    monkeypatch.delenv("ZIPWINNER_MODELS")
    assert CLI.main(["--models-dir", str(root), "models"]) == 0
    assert S.load().models_dir == str(root.resolve())
    assert "Qwen4-35B-A3B-Uncensored" in capsys.readouterr().out


def test_pick_model_by_key_or_part_of_the_name(tmp_path, monkeypatch):
    model_folder(tmp_path, monkeypatch)
    from zipwinner import gguf_scan as G
    found = G.scan(Path(tmp_path / "models"))
    key = found.models[0].key
    assert CLI.pick_model(found, key, "").key == key
    assert CLI.pick_model(found, "q4_k_m", "").key == key
    assert CLI.pick_model(found, "llama", "") is None
    assert CLI.pick_model(found, None, "").key == key                      # nothing remembered: the first that runs


def test_command_entry_runs_as_a_module(tmp_path):
    import subprocess
    terminal = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-m", "zipwinner", "--version"], cwd=str(terminal), capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.startswith("ZipWinner ")


def fake_serving(tmp_path, monkeypatch, config: dict | None = None) -> dict:
    """`zipwinner serve` with the preparation faked (it records what it was given; the run config holds `config`) and a small
    script in place of the server."""
    model_folder(tmp_path, monkeypatch)
    from zipwinner import hardware as H
    from zipwinner import prepare as PR
    monkeypatch.setattr(H, "detect", lambda **kw: two_rx6800())
    monkeypatch.setattr(H, "lan_addresses", lambda: ["192.168.1.50"])
    monkeypatch.setattr(CLI.signal, "signal", lambda *a: None)          # keep pytest's own Ctrl+C
    cfg = tmp_path / "run.json"
    cfg.write_text(json.dumps(config or {}))
    seen = {}

    def fake_prepare(plan, settings, machine, *, models_dir, emit, cancel):
        seen["cards"] = [c.index for c in plan.cards]
        seen["key"] = settings.api_key
        emit(PR.Event("trunk", text="trunk file: written"))
        return PR.Prepared(config_path=cfg, config=dict(config or {}), engine=None)
    monkeypatch.setattr(PR, "prepare", fake_prepare)
    script = tmp_path / "server.py"
    script.write_text("import sys, time\nprint('ready: http://0.0.0.0:' + sys.argv[sys.argv.index('--port') + 1], flush=True)\ntime.sleep(0.3)\n")
    monkeypatch.setattr(R, "SERVER", script)
    return seen


def test_command_serve_prepares_starts_and_prints_the_endpoint(tmp_path, monkeypatch, capsys):
    seen = fake_serving(tmp_path, monkeypatch)
    assert CLI.main(["serve", "--port", "18093"]) == 0
    out = capsys.readouterr().out
    assert seen["cards"] == [0, 1] and "[trunk] trunk file: written" in out
    assert "Endpoint (OpenAI and LM Studio): http://192.168.1.50:18093/v1  http://127.0.0.1:18093/v1" in out
    assert S.load().port == 8080                                        # --port is for this run, not saved


def test_command_serve_saves_a_new_key_but_not_this_runs_address(tmp_path, monkeypatch, capsys):
    seen = fake_serving(tmp_path, monkeypatch)
    s = S.load()
    s.require_api_key = True
    S.save(s)
    assert CLI.main(["serve", "--port", "18094", "--host", "127.0.0.1"]) == 0
    out = capsys.readouterr().out
    kept = S.load()
    assert kept.api_key and seen["key"] == kept.api_key                 # the run config is written with the key that was saved
    assert f"API key made and saved: {kept.api_key}" in out
    assert (kept.port, kept.host) == (8080, "0.0.0.0")                  # --port and --host are for this run only
    assert "Endpoint (OpenAI and LM Studio): http://127.0.0.1:18094/v1" in out and "192.168.1.50" not in out


# ------------------------------------------------------------------------------------------------ out of page-locked RAM
#: the line that ended the user's start on 2x RX 6800 / 64 GB / Linux Mint (engine/include/strata/core/pin_budget.hpp)
PIN_LINE = ("strata serve: layer split, stage 2: verify: mapped staging allocation failed [pinned-memory-exhausted] the OS gave no more "
            "page-locked memory; start again with STRATA_ARENA_PIN_GIB=29 (pin less of the expert arena) or with the low-RAM option")


def test_safer_pin_reads_the_engines_own_value():
    assert R.safer_pin(PIN_LINE, None, 31.4) == 29                            # the user's start (no cap): the engine's value
    assert R.safer_pin(PIN_LINE.replace("=29", "=27"), 29, 31.4) == 27        # capped at 29 and still short: its lower value
    assert R.safer_pin(PIN_LINE, 29, 31.4) == 25                              # its value is not under the cap: 4 GiB less
    bare = "verify: mapped staging allocation failed [pinned-memory-exhausted] the OS gave no more page-locked memory"
    assert R.safer_pin(bare, None, 31.4) == 29 and R.safer_pin(bare, 20, 0.0) == 16
    assert R.safer_pin(bare, None, 0.0) is None and R.safer_pin(bare, 6, 31.4) is None     # nothing above 4 GiB left
    capped = "strata generate: STRATA_ARENA_PIN_GIB=29: the expert arena's pinning is capped\nerror: no card"
    assert R.safer_pin(capped, 29, 31.4) is None                              # another failure is not retried


def test_recent_text_reads_only_this_starts_part_of_the_engine_log(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text("an earlier start: " + PIN_LINE + "\n")                    # serve appends every start to one file
    since = R.log_size(log)
    with open(log, "a") as f:
        f.write("error: something else\n")
    text = R.recent_text(None, log, since)
    assert "something else" in text and "pinned-memory" not in text and R.safer_pin(text, None, 31.4) is None
    assert "pinned-memory" in R.recent_text(None, log, 0)
    assert R.log_size(tmp_path / "none.log") == 0


def test_set_config_env_keeps_the_rest_of_the_run_config(tmp_path):
    p = tmp_path / "run.json"
    p.write_text(json.dumps({"args": ["--x"], "env": {"STRATA_SPLIT_OVERLAP": "1", "STRATA_ARENA_PIN_GIB": "29"}}))
    cfg = R.set_config_env(p, {"STRATA_ARENA_PIN_GIB": 27, "STRATA_PIN_RESERVE_MIB": 640})
    assert cfg == json.loads(p.read_text()) and not list(tmp_path.glob("*.tmp"))
    assert cfg["args"] == ["--x"]
    assert cfg["env"] == {"STRATA_SPLIT_OVERLAP": "1", "STRATA_ARENA_PIN_GIB": "27", "STRATA_PIN_RESERVE_MIB": "640"}
    assert R.pin_of(cfg) == 27 and R.pin_of({"env": {"STRATA_ARENA_PIN_GIB": "0"}}) is None and R.pin_of({}) is None


def pin_server(tmp_path, good: str, hint: str) -> None:
    """A stand-in server that fails as the user's did (the engine naming `hint`) unless the run config locks `good` GiB."""
    (tmp_path / "server.py").write_text(
        "import json, sys, time\n"
        "cfg = json.load(open(sys.argv[sys.argv.index('--config') + 1]))\n"
        f"if (cfg.get('env') or {{}}).get('STRATA_ARENA_PIN_GIB') != {good!r}:\n"
        f"    print({PIN_LINE.replace('=29', '=' + hint)!r}, flush=True)\n"
        "    sys.exit(1)\n"
        "print('ready: http://0.0.0.0:' + sys.argv[sys.argv.index('--port') + 1], flush=True)\n"
        "time.sleep(0.3)\n")


def test_command_serve_starts_again_with_less_locked_ram_and_keeps_it(tmp_path, monkeypatch, capsys):
    """The user's failure, replayed: the first start ends with the engine's [pinned-memory-exhausted] line; serve starts once more with
    the engine's value, which works, and saves it for the next start."""
    fake_serving(tmp_path, monkeypatch, config={"env": {"STRATA_ARENA_PIN_GIB": "29", "STRATA_PIN_RESERVE_MIB": "640"}})
    pin_server(tmp_path, "27", hint="27")
    assert CLI.main(["serve", "--port", "18095"]) == 0
    out = capsys.readouterr().out
    assert "starting again with 27 GiB of the experts locked (was 29 GiB)" in out
    assert "Saved: 27 GiB of locked RAM for the experts" in out and S.load().pin_gib == 27
    assert json.loads((tmp_path / "run.json").read_text())["env"] == {"STRATA_ARENA_PIN_GIB": "27", "STRATA_PIN_RESERVE_MIB": "640"}
    assert S.load().port == 8080


def test_command_serve_tries_once_and_leaves_other_failures_alone(tmp_path, monkeypatch, capsys):
    fake_serving(tmp_path, monkeypatch, config={"env": {"STRATA_ARENA_PIN_GIB": "29"}})
    pin_server(tmp_path, "5", hint="29")                                       # every start fails: one second try (25 GiB), no third
    assert CLI.main(["serve"]) == 1
    out = capsys.readouterr().out
    assert out.count("starting again with") == 1 and "starting again with 25 GiB" in out and S.load().pin_gib == 0
    (tmp_path / "server.py").write_text("import sys\nprint('error: the engine exited: no card', flush=True)\nsys.exit(3)\n")
    assert CLI.main(["serve"]) == 1
    assert "starting again" not in capsys.readouterr().out

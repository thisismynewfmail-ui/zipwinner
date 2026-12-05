"""The `zipwinner` command.

    zipwinner                  the screen (everything: models, settings, themes, the endpoint and its live state)
    zipwinner serve [MODEL]    prepare and serve without the screen; Ctrl+C stops it
    zipwinner models           the models found in the models folder
    zipwinner plan [MODEL]     what a start would do on this computer; nothing is changed
    zipwinner bench            a speed test against the running endpoint
    zipwinner settings         where the settings are kept, and what they hold

MODEL is a model's key (as `zipwinner models` lists it) or a part of its file name; default: the last one chosen.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from zipwinner import NAME, __version__  # noqa: E402
from zipwinner import gguf_scan as G  # noqa: E402
from zipwinner import settings as S  # noqa: E402


def pick_model(found: G.Scan, asked: str | None, remembered: str) -> G.Model | None:
    if asked:
        m = found.by_key(asked)
        if m is not None:
            return m
        low = asked.lower()
        hits = [x for x in found.models if low in x.key or any(low in Path(f).name.lower() for f in x.files)]
        return hits[0] if len(hits) == 1 else None
    return found.by_key(remembered) or next((x for x in found.models if x.supported), None)


def cmd_models(a, s: S.Settings) -> int:
    found = G.scan(s.models_path())
    print(f"Models folder: {found.folder}")
    if not found.models:
        print("  (none: put the model's .gguf files there, with its mmproj-*.gguf for pictures)")
    for m in found.models:
        mark = "*" if m.key == s.model else " "
        print(f"{mark} {m.key}\n    {m.title}  {m.quant}  {G.human_bytes(m.total_bytes)}  "
              f"context {m.context_length or '?'}  pictures: {m.mmproj[0].path.name if m.mmproj else 'no'}  "
              f"{'ready' if m.supported else 'not supported: ' + m.reason}")
    for p in found.problems:
        print(f"  note: {p}")
    return 0


def cmd_plan(a, s: S.Settings) -> int:
    from zipwinner import hardware as H, plan as P  # noqa: PLC0415
    found = G.scan(s.models_path())
    m = pick_model(found, a.model, s.model)
    if m is None:
        print("no such model (zipwinner models lists them)")
        return 1
    machine = H.detect()
    print("This computer: " + machine.summary())
    for p in machine.problems:
        print("  problem: " + p)
    pl = P.make_plan(m, machine, s, models_dir=s.models_path())
    print(f"\n{m.title}")
    for line in P.describe(pl):
        print("  " + line)
    for title, items in (("note", pl.notes), ("warning", pl.warnings), ("cannot start", pl.blockers)):
        for x in items:
            print(f"  {title}: {x}")
    if a.json:
        print(json.dumps({"context": pl.context, "slots": pl.slots, "cards": [c.index for c in pl.cards], "env": pl.env,
                          "vram_need_gib": pl.vram_need_gib, "blockers": pl.blockers}, indent=1))
    return 0 if pl.ready else 2


def cmd_serve(a, s: S.Settings) -> int:
    from zipwinner import hardware as H, plan as P, prepare as PR, runner as R  # noqa: PLC0415
    found = G.scan(s.models_path())
    m = pick_model(found, a.model, s.model)
    if m is None:
        print("no such model (zipwinner models lists them)")
        return 1
    if a.port:
        s.port = a.port
    if a.host:
        s.host = a.host
    machine = H.detect()
    pl = P.make_plan(m, machine, s, models_dir=s.models_path())
    if pl.blockers:
        print("cannot start: " + "; ".join(pl.blockers))
        return 2
    for line in P.describe(pl):
        print("  " + line)
    if s.require_api_key and not s.api_key:
        s.api_key = P.new_key()
        kept = S.load()                     # save the key alone: a --port or --host for this run stays out of the settings
        kept.api_key = s.api_key
        S.save(kept)
        print(f"API key made and saved: {s.api_key}")
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        prepared = PR.prepare(pl, s, machine, models_dir=s.models_path(), cancel=stop,
                              emit=lambda e: print(f"[{e.step}] {e.text}", flush=True) if e.text else None)
    except PR.PrepareError as e:
        print(f"could not prepare the model: {e}")
        return 1
    retry = {"gib": None, "saved": False}

    def show(line) -> None:
        print(line.text, flush=True)
        if line.text.startswith("ready:"):
            urls = ([f"http://{ip}:{s.port}/v1" for ip in H.lan_addresses()] if s.host in ("0.0.0.0", "::", "") else []) + \
                   [f"http://127.0.0.1:{s.port}/v1"]
            print("Endpoint (OpenAI and LM Studio): " + "  ".join(urls) + "\nCtrl+C stops it.", flush=True)
            if retry["gib"] and not retry["saved"]:
                retry["saved"] = True
                kept = S.load()                     # (not this run's --port or --host)
                kept.pin_gib = retry["gib"]
                S.save(kept)
                print(f"Saved: {retry['gib']} GiB of locked RAM for the experts from now on (the pin_gib setting; 0 = auto).", flush=True)
    engine_log = Path(prepared.config["log"]) if (prepared.config or {}).get("log") else None
    cfg = prepared.config or {}
    srv = R.ServerProcess(prepared.config_path, host=s.host, port=s.port, log_path=S.data_dir() / "logs" / "server.log", on_line=show)
    while True:
        since = R.log_size(engine_log)
        srv.start()
        while srv.running() and not stop.is_set():
            time.sleep(0.5)
        if stop.is_set():
            break
        srv.wait_read()
        if srv.state != "failed" or retry["gib"] is not None:
            break
        # the engine ran out of page-locked RAM: once more with less of the expert arena locked (and the value saved once it works)
        before = R.pin_of(cfg)
        gib = R.safer_pin(R.recent_text(srv, engine_log, since), before, machine.pin_limit_gib)
        if gib is None:
            break
        retry["gib"] = gib
        cfg = R.set_config_env(prepared.config_path, {"STRATA_ARENA_PIN_GIB": gib, "STRATA_PIN_RESERVE_MIB": P.PIN_RESERVE_MIB})
        print(f"The graphics driver gave the engine no more locked RAM: starting again with {gib} GiB of the experts locked "
              f"(was {f'{before} GiB' if before else 'all of them'}).", flush=True)
    if srv.running():
        print("stopping the server ...", flush=True)
        srv.stop()
    return 0 if srv.state == "stopped" else 1


def cmd_bench(a, s: S.Settings) -> int:
    from zipwinner import bench as B, plan as P  # noqa: PLC0415
    found = G.scan(s.models_path())
    m = pick_model(found, None, s.model)
    model = P._alias(m, s) if m is not None else "default"
    key = s.api_key if s.require_api_key else None
    res = B.run_bench(f"http://127.0.0.1:{a.port or s.port}", key, model, slots=a.slots or (s.parallel if s.profile == "multi" else 1),
                      rounds=a.rounds, max_tokens=a.max_tokens, emit=lambda t: print(t, flush=True))
    print()
    for line in res.summary():
        print(line)
    if a.json:
        Path(a.json).write_text(json.dumps(res.to_json(), indent=1), encoding="utf-8")
    return 0 if any(r.ok for r in res.single) else 1


def cmd_settings(a, s: S.Settings) -> int:
    print(f"Settings file: {S.settings_path()}")
    print(f"Themes folder: {S.themes_dir()}")
    print(f"Data folder:   {S.data_dir()}")
    print(json.dumps(s.to_json(), indent=1))
    for p in s.problems:
        print("note: " + p)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zipwinner", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"{NAME} {__version__}")
    ap.add_argument("--models-dir", help="the models folder for this run (saved in the settings)")
    sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("serve", help="prepare and serve without the screen")
    sp.add_argument("model", nargs="?")
    sp.add_argument("--port", type=int)
    sp.add_argument("--host")
    sub.add_parser("models", help="the models in the models folder")
    pp = sub.add_parser("plan", help="what a start would do; nothing is changed")
    pp.add_argument("model", nargs="?")
    pp.add_argument("--json", action="store_true")
    bp = sub.add_parser("bench", help="a speed test against the running endpoint")
    bp.add_argument("--port", type=int)
    bp.add_argument("--slots", type=int, help="answers at once for the total-speed part (default: the multi profile's)")
    bp.add_argument("--rounds", type=int, default=3)
    bp.add_argument("--max-tokens", type=int, default=512)
    bp.add_argument("--json", help="write the result to this file")
    sub.add_parser("settings", help="where the settings are kept")
    a = ap.parse_args(argv)
    s = S.load()
    if a.models_dir:
        s.models_dir = str(Path(a.models_dir).expanduser().resolve())
        S.save(s)
    if a.cmd is None:
        try:
            from zipwinner import app  # noqa: PLC0415
        except ImportError as e:
            print(f"the screen needs the 'textual' package ({e}); `zipwinner serve` works without it")
            return 1
        return app.run()
    return {"serve": cmd_serve, "models": cmd_models, "plan": cmd_plan, "bench": cmd_bench, "settings": cmd_settings}[a.cmd](a, s)


if __name__ == "__main__":
    raise SystemExit(main())

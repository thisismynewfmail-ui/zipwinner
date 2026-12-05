"""Get a model ready to serve: the engine, the files the engine reads, and the run config.

Steps, each skipped when its result is already there and still matches the model's files:

  1. disk      enough free space for what is written (the trunk file is about the size of the model's trunk)
  2. engine    the engine for this computer's cards, from Strata's signed release feed (strata_control/shape_engine.py)
  3. trunk     the engine's view of the model: one GGUF with the 40 trunk layers (zipwinner/trunk.py)
  4. pack      the expert index and the tokenizer with the model's own chat template (tools/iq_pack.py)
  5. template  the chat template the endpoint uses: the GGUF's own, or the one chosen in Settings
  6. profile   the uniform expert profile the engine wants beside the pack
  7. draft     the draft layer's runtime (MTP): from the model's own block, a sidecar GGUF, or Qwen's base model
  8. config    the run config serve/server.py starts from (zipwinner/plan.py)

Every step reports through `emit(Event)`, so the screen can show a bar and a line per step. Nothing here starts the server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parent
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import qwen4_family as QF  # noqa: E402

from . import gguf_scan, plan as P  # noqa: E402
from .settings import Settings, data_dir, write_json_atomic  # noqa: E402

STAMP_VERSION = 1
GB = 1e9
STEPS = ("disk", "engine", "trunk", "pack", "template", "profile", "draft", "config")
FALLBACK_TEMPLATE = TERMINAL / "tests" / "data" / "qwen4" / QF.CHAT_TEMPLATE_FILE
GGUF_TEMPLATE_COPY = "chat_template.gguf.jinja"      # the model's own template, kept beside the one in use


@dataclass
class Event:
    step: str
    text: str = ""
    pct: float | None = None           # this step's progress, 0..100
    level: str = "info"                # info | ok | warn | error


@dataclass
class Prepared:
    config_path: Path
    config: dict
    engine: Path | None
    warnings: list = field(default_factory=list)


class PrepareError(RuntimeError):
    pass


class Stopped(PrepareError):
    pass


# ------------------------------------------------------------------------------------------------ helpers
def sources_key(model: gguf_scan.Model) -> list:
    out = []
    for p in model.files:
        try:
            st = Path(p).stat()
            out.append([Path(p).name, st.st_size, st.st_mtime_ns])
        except OSError:
            out.append([Path(p).name, None, None])
    return out


def file_key(p: Path) -> list | None:
    try:
        st = Path(p).stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def read_stamp(paths: P.Paths) -> dict:
    try:
        data = json.loads(paths.stamp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and data.get("version") == STAMP_VERSION else {}
    except (OSError, ValueError):
        return {}


def write_stamp(paths: P.Paths, stamp: dict) -> None:
    write_json_atomic(paths.stamp, {**stamp, "version": STAMP_VERSION})


def free_gb(path: Path) -> float | None:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / GB
    except OSError:
        return None


def run_tool(cmd: list, step: str, emit, cancel: threading.Event | None, cwd: Path = TERMINAL) -> list[str]:
    """Run one preparation program, its lines to the screen; "progress <done> <total>" lines move the step's bar. Stops it
    (and raises Stopped) when `cancel` is set; raises PrepareError with its last lines when it fails."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(TERMINAL) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1, start_new_session=True)
    tail: list[str] = []
    watcher = None
    if cancel is not None:
        def watch():
            while proc.poll() is None:
                if cancel.wait(0.3):
                    _stop_process(proc)
                    return
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        if line.startswith("progress "):
            parts = line.split()
            try:
                done, total = int(parts[1]), max(1, int(parts[2]))
                emit(Event(step, pct=100.0 * done / total, text=f"{done / GB:.1f} of {total / GB:.1f} GB"))
            except (IndexError, ValueError):
                pass
            continue
        tail = (tail + [line])[-40:]
        emit(Event(step, text=line))
    rc = proc.wait()
    if cancel is not None and cancel.is_set():
        raise Stopped("stopped")
    if rc != 0:
        raise PrepareError(f"{Path(str(cmd[1])).name if len(cmd) > 1 else cmd[0]} failed (exit {rc}): " + " | ".join(tail[-3:]))
    return tail


def _stop_process(proc: subprocess.Popen) -> None:
    import signal  # noqa: PLC0415
    for sig, wait in ((signal.SIGINT, 5), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except (OSError, AttributeError):
            try:
                proc.send_signal(sig)
            except OSError:
                return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


# ------------------------------------------------------------------------------------------------ the engine
def engine_source() -> str:
    """Strata's signed release feed (the one `strata update` reads), or $STRATA_UPDATE_FEED."""
    import argparse as _ap  # noqa: PLC0415
    from strata_cli import update_cmd  # noqa: PLC0415
    from strata_control import engine_component as ec  # noqa: PLC0415
    return update_cmd._feed_source(_ap.Namespace(feed=None), ec.components_dir())


def ensure_engine(emit, cancel=None) -> Path | None:
    """The engine program for this PC's cards (installed or updated from the signed feed), or None with the reason emitted."""
    from strata_control import shape_engine  # noqa: PLC0415
    lines: list[str] = []

    def say(text):
        lines.append(str(text))
        emit(Event("engine", text=str(text)))

    exe = shape_engine.ensure(QF.SHAPE, engine_source(), emit=say, cancel=cancel, automatic=True,
                              progress=lambda pct: emit(Event("engine", pct=float(pct))))
    return Path(exe) if exe else None


def engine_lib_dirs(exe: Path) -> list:
    from strata_control import engine_component as ec  # noqa: PLC0415
    try:
        return [str(d) for d in ec.package_lib_dirs(Path(exe).parent)]
    except Exception:  # noqa: BLE001 - an older engine package: the server finds its libraries itself
        return []


def vision_reader(exe: Path | None, device: str, amd: bool) -> Path | None:
    if exe is None:
        return None
    names = (["strata-vision-hip"] if device == "gpu" and amd else []) + ["strata-vision"]
    for n in names:
        p = Path(exe).parent / n
        if p.is_file():
            return p
    return None


# ------------------------------------------------------------------------------------------------ the chat template
def template_text(model: gguf_scan.Model, choice: str) -> tuple[str | None, str]:
    """The chat template the Settings choice names: "" the GGUF's own, "name:<x>" one of the GGUF's named templates,
    else a file. -> (text or None, where it came from)."""
    choice = (choice or "").strip()
    if not choice:
        return model.chat_template, "the GGUF's own (tokenizer.chat_template)"
    if choice.startswith("name:"):
        name = choice[5:]
        text = model.head.chat_templates.get(name)
        return text, f"the GGUF's named template {name!r}"
    p = Path(choice).expanduser()
    try:
        return p.read_text(encoding="utf-8"), f"the file {p}"
    except OSError:
        return None, f"the file {p} (not readable)"


def apply_template(paths: P.Paths, model: gguf_scan.Model, settings: Settings, emit) -> str:
    """Put the chosen template at <pack>/tokenizer/chat_template.jinja, the file the server reads. Returns its sha256."""
    tok = paths.tokenizer
    tok.mkdir(parents=True, exist_ok=True)
    live = tok / QF.CHAT_TEMPLATE_FILE
    own = tok / GGUF_TEMPLATE_COPY
    if model.chat_template:
        own.write_text(model.chat_template, encoding="utf-8")
    elif live.is_file() and not own.is_file():
        shutil.copyfile(live, own)
    text, where = template_text(model, settings.chat_template)
    if text is None and settings.chat_template:
        emit(Event("template", level="warn", text=f"the chosen chat template ({where}) could not be used: the GGUF's own is used"))
        text, where = template_text(model, "")
    if text is None and own.is_file():
        text = own.read_text(encoding="utf-8")
    if text is None and FALLBACK_TEMPLATE.is_file():
        text, where = FALLBACK_TEMPLATE.read_text(encoding="utf-8"), "Qwen4's published template (the GGUF has none)"
        emit(Event("template", level="warn", text="the GGUF has no chat template: Qwen4-35B-A3B's published one is used"))
    if text is None:
        raise PrepareError("the model has no chat template and none was chosen in Settings")
    tmp = live.with_name(live.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, live)
    emit(Event("template", level="ok", text=f"chat template: {where}"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------ the draft layer
def build_draft(plan: P.Plan, paths: P.Paths, emit, cancel, stamp: dict) -> bool:
    """The draft layer's runtime at paths.mtp_rt. Never stops the preparation: a failure is a warning and MTP is off."""
    model = plan.model
    if plan.mtp == "off" or not plan.mtp_source:
        return False
    if plan.mtp_source == "in-file":
        files = [str(p) for p in model.files]
    elif plan.mtp_source == "sidecar":
        files = [str(model.mtp_sidecars[0].path)]
    else:
        files = None
    key = {"source": plan.mtp_source, "files": [[Path(f).name, *(file_key(Path(f)) or [])] for f in files] if files else "qwen-base"}
    if (paths.mtp_rt / "dense.bin").is_file() and stamp.get("draft") == key:
        emit(Event("draft", level="ok", text="draft layer: already built", pct=100.0))
        return True
    try:
        if files is not None:
            emit(Event("draft", text=f"building the draft layer from {P.MTP_SOURCE_WORDS[plan.mtp_source]} (a few minutes, one time) ..."))
            run_tool([sys.executable, "-m", "zipwinner.mtp_build", "--out", str(paths.mtp_rt), *files], "draft", emit, cancel)
        else:
            build_qwen_base_draft(paths, emit, cancel)
    except Stopped:
        raise
    except (PrepareError, OSError) as e:
        emit(Event("draft", level="warn", text=f"the draft layer could not be built ({e}): MTP is off"))
        return False
    if not (paths.mtp_rt / "dense.bin").is_file():
        emit(Event("draft", level="warn", text="the draft layer's runtime was not written: MTP is off"))
        return False
    stamp["draft"] = key
    emit(Event("draft", level="ok", text="draft layer: ready", pct=100.0))
    return True


def build_qwen_base_draft(paths: P.Paths, emit, cancel) -> None:
    """Strata setup's route for a GGUF without a draft block: fetch only the MTP tensors of Qwen's own Qwen4-35B-A3B at the
    pinned revision (public Hugging Face, range requests), pack them with Q8_0 experts, make the runtime."""
    fetch, pack, make = (TERMINAL / t for t in QF.GGUF_MTP_CHAIN)
    missing = [str(t) for t in (fetch, pack, make) if not t.is_file()]
    if missing:
        raise PrepareError(f"the tool {Path(missing[0]).name} is not in this copy of Strata")
    work = paths.root / QF.GGUF_MTP_WORKDIR
    packed = work / QF.GGUF_MTP_PACKED
    repo = f"https://huggingface.co/{QF.MTP_REPO}/resolve/{QF.HF_REVISION}/"
    work.mkdir(parents=True, exist_ok=True)
    emit(Event("draft", text="fetching the draft layer of Qwen's base model (about 5 GB, temporary) ..."))
    run_tool([sys.executable, str(fetch), "fetch", "--out", str(work), "--repo", repo], "draft", emit, cancel)
    emit(Event("draft", text="packing the draft layer ..."))
    run_tool([sys.executable, str(pack), "--src", str(work), "--experts", "q8_0", "--out", str(packed)], "draft", emit, cancel)
    emit(Event("draft", text="making the draft layer's runtime ..."))
    run_tool([sys.executable, str(make), "--gguf", str(packed), "--out", str(paths.mtp_rt)], "draft", emit, cancel)
    shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ all of it
def disk_needed_gb(plan: P.Plan, paths: P.Paths, stamp: dict) -> float:
    need = 0.0
    if not paths.trunk.is_file() or stamp.get("trunk_for") != sources_key(plan.model):
        need += plan.model.trunk_bytes / GB + 0.5
    if not (paths.pack / "native_experts.txt").is_file():
        need += 1.0
    if plan.mtp != "off" and not (paths.mtp_rt / "dense.bin").is_file():
        need += 1.0 + (5.5 if plan.mtp_source == "qwen-base" else 0.0)
    return need


def prepare(plan: P.Plan, settings: Settings, machine, *, models_dir: Path, emit=lambda e: None,
            cancel: threading.Event | None = None, log: Path | None = None) -> Prepared:
    """Everything before the server starts. Raises PrepareError (Stopped when `cancel` was set) with a plain sentence."""
    if plan.blockers:
        raise PrepareError(plan.blockers[0])
    model = plan.model
    paths = P.paths_for(model, models_dir)
    paths.root.mkdir(parents=True, exist_ok=True)
    stamp = read_stamp(paths)
    warnings: list[str] = []

    def warn(step, text):
        warnings.append(text)
        emit(Event(step, level="warn", text=text))

    def check():
        if cancel is not None and cancel.is_set():
            raise Stopped("stopped")

    # 1. disk
    need = disk_needed_gb(plan, paths, stamp)
    free = free_gb(paths.root)
    if need and free is not None and free < need:
        raise PrepareError(f"not enough free disk space beside the model: about {need:.0f} GB is written and {free:.0f} GB is free "
                           f"({paths.root})")
    emit(Event("disk", level="ok", pct=100.0, text=f"disk: {need:.1f} GB to write, {free:.0f} GB free" if free is not None else "disk: ok"))
    check()

    # 2. engine
    emit(Event("engine", text="checking the engine for this computer's cards ..."))
    exe = ensure_engine(emit, cancel)
    if exe is None:
        raise PrepareError("no engine could be installed for this computer (the reason is in the log above)")
    emit(Event("engine", level="ok", pct=100.0, text=f"engine: {exe}"))
    check()

    # 3. trunk
    src_key = sources_key(model)
    if paths.trunk.is_file() and stamp.get("trunk_for") == src_key:
        emit(Event("trunk", level="ok", pct=100.0, text="trunk file: already prepared"))
    else:
        emit(Event("trunk", text=f"writing the engine's trunk file ({model.trunk_bytes / GB:.0f} GB, one time) ..."))
        stamp.pop("pack_for", None)
        run_tool([sys.executable, "-m", "zipwinner.trunk", "--out", str(paths.trunk), *[str(p) for p in model.files]], "trunk", emit, cancel)
        stamp["trunk_for"] = src_key
        write_stamp(paths, stamp)
        emit(Event("trunk", level="ok", pct=100.0, text="trunk file: written"))
    check()

    # 4. pack
    trunk_key = file_key(paths.trunk)
    if (paths.pack / "native_experts.txt").is_file() and (paths.tokenizer / "vocab.json").is_file() and stamp.get("pack_for") == trunk_key:
        emit(Event("pack", level="ok", pct=100.0, text="pack: already prepared"))
    else:
        emit(Event("pack", text="indexing the experts and exporting the tokenizer ..."))
        shutil.rmtree(paths.pack, ignore_errors=True)
        run_tool([sys.executable, str(TERMINAL / "tools" / "iq_pack.py"), "--gguf", str(paths.trunk), "--out", str(paths.pack), "--compat-bf16"],
                 "pack", emit, cancel)
        if not (paths.tokenizer / "vocab.json").is_file():
            raise PrepareError("the tokenizer could not be exported from the model file")
        stamp["pack_for"] = trunk_key
        write_stamp(paths, stamp)
        emit(Event("pack", level="ok", pct=100.0, text="pack: written"))
    check()

    # 5. template
    stamp["template_sha256"] = apply_template(paths, model, settings, emit)
    emit(Event("template", pct=100.0))

    # 6. profile
    if not paths.profile.is_file():
        QF.write_uniform_profile(paths.profile)
    emit(Event("profile", level="ok", pct=100.0, text="expert profile: ready"))
    check()

    # 7. draft
    has_draft = build_draft(plan, paths, emit, cancel, stamp)
    if plan.mtp != "off" and not has_draft:
        warnings.append("MTP is off: the draft layer could not be built")
    write_stamp(paths, stamp)
    check()

    # 8. config
    amd = any(c.vendor == "amd" for c in plan.cards)
    reader = vision_reader(exe, plan.vision_device, amd) if plan.mmproj is not None else None
    if plan.mmproj is not None and reader is None:
        warn("config", "the engine package has no picture reader program: pictures are off")
    from strata_control import shape_engine  # noqa: PLC0415
    logs = data_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cfg = P.run_config(plan, paths, settings, engine_ref=shape_engine.reference(QF.SHAPE), lib_dirs=engine_lib_dirs(exe),
                       vision_exe=reader, log=log or (logs / f"engine-{model.key}.log"), machine=machine,
                       vision_threads=max(1, min(8, (getattr(machine, "cpu_cores", 0) or os.cpu_count() or 2))))
    write_json_atomic(paths.run_config, cfg)
    stamp["prepared_at"] = int(time.time())
    write_stamp(paths, stamp)
    emit(Event("config", level="ok", pct=100.0, text=f"run config: {paths.run_config}"))
    return Prepared(config_path=paths.run_config, config=cfg, engine=exe, warnings=warnings)


def main(argv=None) -> int:
    """`python -m zipwinner.prepare <model key>`: prepare one model from the command line (what the screen's Prepare does)."""
    from . import hardware, settings as S  # noqa: PLC0415
    ap = argparse.ArgumentParser(description="Prepare a model in the models folder for serving.")
    ap.add_argument("model", nargs="?", help="the model's key or file name (default: the one chosen in Settings)")
    a = ap.parse_args(argv)
    s = S.load()
    found = gguf_scan.scan(s.models_path())
    m = found.by_key(a.model or s.model) if (a.model or s.model) else (found.models[0] if found.models else None)
    if m is None:
        print("no such model in " + str(s.models_path()))
        return 1
    machine = hardware.detect()
    pl = P.make_plan(m, machine, s, models_dir=s.models_path())

    def show(e: Event):
        if e.text:
            print(f"[{e.step}] {e.text}", flush=True)
    try:
        prepare(pl, s, machine, models_dir=s.models_path(), emit=show)
    except PrepareError as e:
        print(f"could not prepare {m.title}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

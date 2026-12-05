"""The API server's process, its logs, and its live state for the side panel.

`ServerProcess` starts serve/server.py with the prepared run config, keeps its last lines, and stops it the way a person
would (Ctrl+C first, so the engine ends cleanly and gives the cards back). `Api` reads what the running server says
about itself: GET /metrics (what it is doing, speeds, the cards), /v1/status (uptime) and the request monitor
(/api/requests: the text of the answer being written). `LogTail` follows the engine's own log file.
"""
from __future__ import annotations

import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parent
SERVER = TERMINAL / "serve" / "server.py"
LINES = 2000


@dataclass
class Line:
    t: float
    source: str          # server | engine | zipwinner
    text: str
    level: str = "info"  # info | warn | error | ok


def level_of(text: str) -> str:
    low = text.lower()
    if "traceback" in low or "error" in low or "failed" in low or "could not" in low:
        return "error"
    if "warning" in low or "warn" in low:
        return "warn"
    if low.startswith("ready:"):
        return "ok"
    return "info"


class ServerProcess:
    """serve/server.py in its own process group. `state`: starting | ready | stopping | stopped | failed."""

    def __init__(self, config_path: Path, *, host: str, port: int, log_path: Path, on_line=None, python: str | None = None):
        self.config_path = Path(config_path)
        self.host, self.port = host, int(port)
        self.log_path = Path(log_path)
        self.ready_path = self.log_path.with_suffix(".ready.json")
        self.on_line = on_line
        self.python = python or sys.executable
        self.proc: subprocess.Popen | None = None
        self.lines: collections.deque = collections.deque(maxlen=LINES)
        self.state = "stopped"
        self.started_at: float | None = None
        self.ready_at: float | None = None
        self.exit_code: int | None = None
        self._lock = threading.Lock()

    def command(self) -> list[str]:
        return [self.python, str(SERVER), "--engine", "strata", "--config", str(self.config_path), "--host", self.host,
                "--port", str(self.port), "--ready-file", str(self.ready_path)]

    def start(self) -> None:
        if self.running():
            return
        try:
            self.ready_path.unlink()
        except OSError:
            pass
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTHONIOENCODING", "utf-8")
        with self._lock:
            self.lines.clear()                        # tail() is this start's lines only
        self.exit_code = None
        self.ready_at = None
        self.started_at = time.time()
        self.state = "starting"
        self.proc = subprocess.Popen(self.command(), cwd=str(TERMINAL), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
                                     start_new_session=True)
        self._reader = threading.Thread(target=self._read, args=(self.proc,), daemon=True, name="zipwinner-server-out")
        self._reader.start()

    def wait_read(self, timeout: float = 10.0) -> None:
        """After the process ended: wait until its last lines are read and `state` says how it ended."""
        reader = getattr(self, "_reader", None)
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout)

    def _read(self, proc: subprocess.Popen) -> None:
        with open(self.log_path, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(self.command())}\n")
            for raw in proc.stdout:
                text = raw.rstrip("\n")
                log.write(text + "\n")
                log.flush()
                line = Line(time.time(), "server", text, level_of(text))
                with self._lock:
                    self.lines.append(line)
                if text.startswith("ready:") and self.state == "starting":
                    self.state = "ready"
                    self.ready_at = time.time()
                if self.on_line is not None:
                    try:
                        self.on_line(line)
                    except Exception:  # noqa: BLE001 - the screen's trouble is not the server's
                        pass
        code = proc.wait()
        self.exit_code = code
        if self.state != "stopping":
            self.state = "failed" if code not in (0, None, -signal.SIGINT, 130) or self.ready_at is None else "stopped"
        else:
            self.state = "stopped"
        if self.on_line is not None:
            try:
                self.on_line(Line(time.time(), "zipwinner", f"the server ended (exit code {code})",
                                  "ok" if self.state == "stopped" else "error"))
            except Exception:  # noqa: BLE001
                pass

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ready(self) -> bool:
        return self.state == "ready" and self.running()

    def uptime_s(self) -> float | None:
        return (time.time() - self.ready_at) if self.ready_at and self.running() else None

    def stop(self, wait: float = 30.0) -> None:
        """Ctrl+C to the server (it ends the engine and gives the cards back), then SIGTERM, then SIGKILL."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            self.state = "stopped" if self.state != "failed" else self.state
            return
        self.state = "stopping"
        for sig, t in ((signal.SIGINT, wait), (signal.SIGTERM, 10.0), (signal.SIGKILL, 5.0)):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.send_signal(sig)
                except OSError:
                    break
            try:
                proc.wait(t)
                break
            except subprocess.TimeoutExpired:
                continue
        self.state = "stopped"

    def tail(self, n: int = 200) -> list[Line]:
        with self._lock:
            return list(self.lines)[-n:]


class LogTail:
    """New lines of a growing file (the engine's log), from where it was when this started."""

    def __init__(self, path: Path | None, from_end: bool = True):
        self.path = Path(path) if path else None
        self.pos = 0
        self.inode = None
        if self.path is not None and from_end:
            try:
                st = self.path.stat()
                self.pos, self.inode = st.st_size, st.st_ino
            except OSError:
                pass
        self.start = self.pos                         # where this run's part of the file begins

    def read(self, limit: int = 400) -> list[str]:
        if self.path is None:
            return []
        try:
            st = self.path.stat()
        except OSError:
            return []
        if self.inode is not None and st.st_ino != self.inode or st.st_size < self.pos:
            self.pos = 0                                  # a new file (rotated or rewritten)
        self.inode = st.st_ino
        if st.st_size == self.pos:
            return []
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read(min(st.st_size - self.pos, 1 << 20))
        except OSError:
            return []
        cut = data.rfind(b"\n")
        if cut < 0:
            return []
        self.pos += cut + 1
        return [x.decode("utf-8", "replace") for x in data[:cut].split(b"\n") if x.strip()][-limit:]


@dataclass
class Snapshot:
    """What the side panel shows, from one round of reads."""
    ok: bool = False
    state: str = "offline"            # offline | loading | idle | reading | generating | unloaded
    metrics: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    current: dict | None = None       # the newest request record, with its text while it is written
    error: str | None = None
    at: float = 0.0


class Api:
    """The running server, read over HTTP on this PC."""

    def __init__(self, port: int, api_key: str | None = None, host: str = "127.0.0.1"):
        self.base = f"http://{host}:{int(port)}"
        self.key = api_key if api_key and api_key != "none" else None
        self.last_id: str | None = None

    def get(self, path: str, timeout: float = 2.0):
        req = urllib.request.Request(self.base + path, headers={"Authorization": f"Bearer {self.key}"} if self.key else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"null")

    def post(self, path: str, body: dict, timeout: float = 600.0):
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"null")

    def snapshot(self, with_text: bool = True) -> Snapshot:
        snap = Snapshot(at=time.time())
        try:
            snap.metrics = self.get("/metrics") or {}
            snap.ok = True
        except (urllib.error.URLError, OSError, ValueError) as e:
            snap.error = str(getattr(e, "reason", e))
            return snap
        live = snap.metrics.get("live") or {}
        snap.state = live.get("state") or "idle"
        try:
            snap.status = self.get("/v1/status") or {}
        except (urllib.error.URLError, OSError, ValueError):
            snap.status = {}
        if with_text:
            snap.current = self.current_request()
        return snap

    def current_request(self) -> dict | None:
        """The newest request the monitor holds, with its answer text so far (the monitor's own record)."""
        try:
            listing = self.get("/api/requests") or {}
        except (urllib.error.URLError, OSError, ValueError):
            return None
        records = listing.get("requests") if isinstance(listing, dict) else None
        if not records:
            return None
        newest = max(records, key=lambda r: r.get("started_at") or 0)
        try:
            full = self.get("/api/requests?id=" + str(newest.get("id")))
        except (urllib.error.URLError, OSError, ValueError):
            full = None
        return full if isinstance(full, dict) else newest


# ------------------------------------------------------------------------------------------------ out of page-locked memory
#: the engine's words when the OS gave it no more page-locked RAM (engine/include/strata/core/pin_budget.hpp pin_exhausted_hint)
PIN_EXHAUSTED = re.compile(r"\[pinned-memory-exhausted\]|mapped staging allocation failed")
PIN_HINT = re.compile(r"start again with STRATA_ARENA_PIN_GIB=(\d+)")
PIN_STEP_GIB = 4                     # less locked per second try when the engine named no value
PIN_FLOOR_GIB = 4


def log_size(path: Path | None) -> int:
    try:
        return Path(path).stat().st_size if path else 0
    except OSError:
        return 0


def recent_text(srv: ServerProcess | None, engine_log: Path | None = None, since: int = 0, tail_bytes: int = 256 << 10) -> str:
    """The server's last lines and what the engine wrote to its log since `since` (its size when this start began; serve appends
    every start to the same file, so an earlier start's words are left out): where a failed start says why."""
    parts = [ln.text for ln in srv.tail(400)] if srv is not None else []
    if engine_log is not None:
        try:
            with open(engine_log, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                if size < since:                      # a new file
                    since = 0
                f.seek(max(since, size - tail_bytes))
                parts.append(f.read().decode("utf-8", "replace"))
        except OSError:
            pass
    return "\n".join(parts)


def safer_pin(text: str, current: int | None, limit_gib: float = 0.0) -> int | None:
    """After a start that ran out of page-locked RAM: the STRATA_ARENA_PIN_GIB to start again with.  The engine's own value (what it
    pinned, less 2 GiB) when it is lower than the cap it had; else PIN_STEP_GIB under that cap (or 2 GiB under the driver's limit when
    there was none).  None when the start did not end that way, or when nothing above PIN_FLOOR_GIB is left to try."""
    if not PIN_EXHAUSTED.search(text or ""):
        return None
    hints = [int(h) for h in PIN_HINT.findall(text)]
    if hints and hints[-1] >= PIN_FLOOR_GIB and (current is None or hints[-1] < current):
        return hints[-1]
    if current:
        nxt = current - PIN_STEP_GIB
    elif limit_gib > 0:
        nxt = int(limit_gib) - 2
    else:
        return None
    return nxt if nxt >= PIN_FLOOR_GIB else None


def pin_of(config: dict | None) -> int | None:
    """The STRATA_ARENA_PIN_GIB a run config gives the engine (a number above 0), else None."""
    v = str(((config or {}).get("env") or {}).get("STRATA_ARENA_PIN_GIB", "")).strip()
    return int(v) if v.isdigit() and int(v) > 0 else None


def set_config_env(config_path: Path, values: dict) -> dict:
    """Put these engine environment values into the run config (written in place, atomically); the new config."""
    config_path = Path(config_path)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    env = dict(cfg.get("env") or {})
    env.update({str(k): str(v) for k, v in values.items()})
    cfg["env"] = env
    tmp = config_path.with_name(config_path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, config_path)
    return cfg


# ------------------------------------------------------------------------------------------------ loading
LOAD_PCT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
LOAD_OF = re.compile(r"\b(?:layer|layers|tensor|tensors|block|blocks|experts?)\D{0,12}(\d+)\s*(?:/|of)\s*(\d+)", re.I)


def load_fraction(lines: list[str]) -> float | None:
    """A loading fraction from the newest engine line that states one ("layer 12/40", "37%"), or None."""
    for text in reversed(lines[-50:]):
        m = LOAD_OF.search(text)
        if m and int(m.group(2)) > 0:
            return max(0.0, min(1.0, int(m.group(1)) / int(m.group(2))))
        m = LOAD_PCT.search(text)
        if m and "load" in text.lower():
            return max(0.0, min(1.0, float(m.group(1)) / 100.0))
    return None


def vram_fraction(used_now_gib: float, used_before_gib: float, expected_gib: float) -> float | None:
    """How far the weights' copy onto the cards has come, from the cards' memory use (an estimate: the engine also
    allocates its buffers)."""
    if expected_gib <= 0.5:
        return None
    return max(0.0, min(0.99, (used_now_gib - used_before_gib) / expected_gib))

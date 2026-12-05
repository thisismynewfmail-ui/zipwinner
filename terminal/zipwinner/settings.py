"""ZipWinner's settings: one JSON file that survives restarts, and the colour themes (built in, or saved by the user).

    ~/.config/zipwinner/settings.json        every choice on the Settings screen
    ~/.config/zipwinner/themes/<name>.json   themes the user made ({"name", "dark", "primary", ...})

$XDG_CONFIG_HOME moves both; $ZIPWINNER_CONFIG names another settings file.  A value that is missing or wrong in the file
falls back to its default (with the reason in `Settings.problems`), so an old or hand-edited file never stops the app.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parents[2]          # the checkout (or the installed Terminal's folder)


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "zipwinner"


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "zipwinner"


def settings_path() -> Path:
    raw = os.environ.get("ZIPWINNER_CONFIG")
    return Path(raw).expanduser() if raw else config_dir() / "settings.json"


def default_models_dir() -> Path:
    raw = os.environ.get("ZIPWINNER_MODELS")
    if raw:
        return Path(raw).expanduser()
    return APP_DIR / "models"


CONTEXTS = (8192, 16384, 32768, 65536, 131072, 196608, 262144)
KV_FORMATS = ("int8", "fp16", "k8v4", "q4_0")
EFFORTS = ("off", "low", "high", "xhigh")
MTP_MODES = ("on", "auto", "off")
MTP_SOURCES = ("auto", "in-file", "sidecar", "qwen-base")   # where the draft layer comes from (auto: the model's own, else Qwen's)
VISION_DEVICES = ("cpu", "gpu")
SPEED_PROFILES = ("single", "multi")       # one fast answer at a time / several answers at once


@dataclass
class Settings:
    # ---- the model
    models_dir: str = ""                   # "" = <app>/models
    model: str = ""                        # the key of the last model chosen (gguf_scan.Model.key)
    autostart: bool = False                # start the last model when ZipWinner opens
    # ---- the endpoint
    host: str = "0.0.0.0"                  # every network interface: http://<this computer's address>:8080/v1
    port: int = 8080
    require_api_key: bool = False
    api_key: str = ""
    model_alias: str = ""                  # the id clients see in /v1/models ("" = from the file's name)
    live_tokens: bool = True               # keep the running answer's text for the right panel (this computer only)
    # ---- how it runs
    context: int = 0                       # 0 = auto (the largest that fits, at most the model's own)
    kv: str = "int8"
    profile: str = "single"                # single: the fastest single answer; multi: several requests at once
    parallel: int = 4                      # request slots when profile is "multi"
    gpus: str = "all"                      # "all" or "0,1"
    layer_split: str = "auto"              # "auto" or the first layer of each later card ("20")
    mtp: str = "on"                        # the draft layer (MTP): on | auto | off
    mtp_k: int = 3                         # tokens drafted per step
    mtp_source: str = "auto"               # auto | in-file | sidecar | qwen-base
    vision: bool = True
    vision_device: str = "cpu"
    vision_tokens: int = 0                 # 0 = the reader's default
    mmproj: str = ""                       # "" = the best one beside the model
    effort: str = "high"                   # Qwen4 thinking effort for requests that name none
    # ---- sampling: None = the model's own (from its GGUF, else its generation_config.json, else the model card)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    chat_template: str = ""                # "" = the GGUF's own; else a .jinja file
    # ---- speed switches (the engine's; each says where it was measured)
    split_overlap: bool = True             # STRATA_SPLIT_OVERLAP=1
    hc_persist: bool = True                # STRATA_HC_PERSIST=1 (RDNA2)
    pipeline_windows: bool = False         # --pipeline-windows 2 (experimental on RX 6000)
    prefill_chunk: int = 0                 # 0 = auto: 2,048 tokens on 16 GB cards (smaller prompt buffers), else 4,096
    vram_reserve_mib: int = 512
    pin_gib: int = 0                       # AMD on Linux: the expert arena's page-locked RAM in GiB (STRATA_ARENA_PIN_GIB); 0 = auto, 2 GiB
                                           # under what the driver allows; a start that ran out of it saves the value that worked here
    extra_args: str = ""                   # more engine flags, as typed
    extra_env: str = ""                    # more environment, NAME=value separated by spaces
    # ---- the screen
    theme: str = "zipwinner"
    show_thinking: bool = True
    log_lines: int = 400
    refresh_s: float = 0.5
    # ---- kept from the file, not ours
    problems: list = field(default_factory=list, repr=False, compare=False)

    # -------------------------------------------------------------------------------- derived
    def models_path(self) -> Path:
        return Path(self.models_dir).expanduser() if self.models_dir.strip() else default_models_dir()

    def gpu_list(self, available: list[int]) -> list[int]:
        if str(self.gpus).strip().lower() in ("", "all"):
            return list(available)
        want = []
        for part in str(self.gpus).replace(" ", "").split(","):
            if part.isdigit() and int(part) in available and int(part) not in want:
                want.append(int(part))
        return want or list(available)

    def sampling_overrides(self) -> dict:
        out = {}
        for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"):
            v = getattr(self, k)
            if v is not None:
                out[k] = v
        return out

    def env_pairs(self) -> dict:
        out = {}
        for tok in str(self.extra_env or "").split():
            k, sep, v = tok.partition("=")
            if sep and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                out[k] = v
        return out

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("problems", None)
        return d


_FIELDS = {f.name: f for f in fields(Settings) if f.name != "problems"}
_DEFAULTS = Settings()


def _check(name: str, value: Any) -> tuple[bool, Any]:
    """(ok, cleaned value) for one setting."""
    default = getattr(_DEFAULTS, name)
    if name in ("temperature", "top_p", "min_p", "presence_penalty", "repetition_penalty"):
        if value is None:
            return True, None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, default
        v = float(value)
        limits = {"temperature": (0.0, 5.0), "top_p": (0.0001, 1.0), "min_p": (0.0, 1.0), "presence_penalty": (0.0, 2.0),
                  "repetition_penalty": (0.01, 3.0)}[name]
        return (limits[0] <= v <= limits[1]), (v if limits[0] <= v <= limits[1] else default)
    if name == "top_k":
        if value is None:
            return True, None
        ok = isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 64
        return ok, value if ok else default
    if isinstance(default, bool):
        return isinstance(value, bool), value if isinstance(value, bool) else default
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            return False, default
        lo, hi = {"port": (1, 65535), "parallel": (1, 16), "mtp_k": (1, 6), "context": (0, 1048576), "vision_tokens": (0, 4096),
                  "prefill_chunk": (0, 16384), "vram_reserve_mib": (0, 8192), "pin_gib": (0, 4096), "log_lines": (50, 5000)}.get(name, (-(1 << 31), 1 << 31))
        ok = lo <= value <= hi and not (name == "prefill_chunk" and 0 < value < 256)
        return ok, value if ok else default
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, default
        ok = 0.1 <= float(value) <= 5.0 if name == "refresh_s" else True
        return ok, float(value) if ok else default
    if isinstance(default, str):
        if not isinstance(value, str):
            return False, default
        choices = {"kv": KV_FORMATS, "effort": EFFORTS, "mtp": MTP_MODES, "mtp_source": MTP_SOURCES, "vision_device": VISION_DEVICES, "profile": SPEED_PROFILES}.get(name)
        if choices and value not in choices:
            return False, default
        if name == "layer_split" and not re.fullmatch(r"auto|\d+(,\d+)*", value):
            return False, default
        if name == "gpus" and not re.fullmatch(r"all|\d+(,\d+)*", value.replace(" ", "")):
            return False, default
        return True, value
    return True, value


def from_dict(data: dict) -> Settings:
    s = Settings()
    if not isinstance(data, dict):
        s.problems.append("the settings file is not a JSON object: the defaults are used")
        return s
    for name in _FIELDS:
        if name not in data:
            continue
        ok, value = _check(name, data[name])
        setattr(s, name, value)
        if not ok:
            s.problems.append(f"{name}: {data[name]!r} is not a valid value, so the default ({value!r}) is used")
    return s


def load(path: Path | None = None) -> Settings:
    p = Path(path) if path else settings_path()
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Settings()
    except OSError as e:
        s = Settings()
        s.problems.append(f"the settings file {p} could not be read ({e}): the defaults are used")
        return s
    try:
        data = json.loads(raw)
    except ValueError as e:
        s = Settings()
        s.problems.append(f"the settings file {p} is not valid JSON ({e}): the defaults are used, the file is kept as {p.name}.bad")
        try:
            p.replace(p.with_name(p.name + ".bad"))
        except OSError:
            pass
        return s
    return from_dict(data)


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save(s: Settings, path: Path | None = None) -> Path:
    p = Path(path) if path else settings_path()
    write_json_atomic(p, s.to_json())
    return p


def update(s: Settings, **changes) -> list[str]:
    """Set several values through the same checks as the file; returns the problems (empty: all were set)."""
    problems = []
    for name, value in changes.items():
        if name not in _FIELDS:
            problems.append(f"{name}: no such setting")
            continue
        ok, cleaned = _check(name, value)
        if ok:
            setattr(s, name, cleaned)
        else:
            problems.append(f"{name}: {value!r} is not a valid value")
    return problems


# ================================================================================================ themes
THEME_KEYS = ("primary", "secondary", "accent", "foreground", "background", "surface", "panel", "success", "warning", "error")
_COLOR = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

#: ZipWinner's own themes (Textual's built-in ones are offered too)
BUILTIN_THEMES = {
    "zipwinner": {"dark": True, "primary": "#ff7a18", "secondary": "#36c5f0", "accent": "#ffd166", "foreground": "#e6e6e6",
                  "background": "#101216", "surface": "#171a21", "panel": "#1f2430", "success": "#3ddc84", "warning": "#ffb020",
                  "error": "#ff4d4f"},
    "zipwinner-light": {"dark": False, "primary": "#d9480f", "secondary": "#1971c2", "accent": "#f08c00", "foreground": "#1b1b1f",
                        "background": "#f7f7f9", "surface": "#ffffff", "panel": "#e9ecef", "success": "#2b8a3e", "warning": "#e67700",
                        "error": "#c92a2a"},
    "radeon": {"dark": True, "primary": "#ed1c24", "secondary": "#9aa0a6", "accent": "#ff6b6b", "foreground": "#f1f1f1",
               "background": "#0b0b0d", "surface": "#141418", "panel": "#22232a", "success": "#51cf66", "warning": "#fcc419",
               "error": "#ff6b6b"},
    "matrix": {"dark": True, "primary": "#00ff66", "secondary": "#00c853", "accent": "#b9f6ca", "foreground": "#c8facc",
               "background": "#000000", "surface": "#030d05", "panel": "#08200d", "success": "#00e676", "warning": "#ffea00",
               "error": "#ff1744"},
}


def themes_dir() -> Path:
    return config_dir() / "themes"


def clean_theme(data: dict) -> tuple[dict | None, str | None]:
    if not isinstance(data, dict):
        return None, "a theme is a JSON object"
    out: dict = {"dark": bool(data.get("dark", True))}
    for k in THEME_KEYS:
        v = data.get(k)
        if v is None:
            continue
        if not isinstance(v, str) or not _COLOR.match(v.strip()):
            return None, f"{k}: {v!r} is not a colour like #ff7a18"
        out[k] = v.strip().lower()
    if "primary" not in out:
        return None, "a theme needs at least a primary colour"
    return out, None


def theme_name_ok(name: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", name or ""))


def user_themes() -> dict:
    out = {}
    d = themes_dir()
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        theme, _ = clean_theme(data)
        if theme is not None and theme_name_ok(p.stem):
            out[p.stem] = theme
    return out


def save_theme(name: str, colors: dict) -> Path:
    if not theme_name_ok(name):
        raise ValueError("a theme name is lower-case letters, digits, - and _ (up to 40)")
    theme, err = clean_theme(colors)
    if err:
        raise ValueError(err)
    p = themes_dir() / f"{name}.json"
    write_json_atomic(p, {"name": name, **theme})
    return p


def delete_theme(name: str) -> bool:
    p = themes_dir() / f"{name}.json"
    try:
        p.unlink()
        return True
    except OSError:
        return False

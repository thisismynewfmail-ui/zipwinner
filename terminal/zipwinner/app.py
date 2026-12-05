"""ZipWinner's screen: pick a model from the models folder, set everything, start the endpoint, watch it work.

Left: tabs for Models, Plan, Settings, Themes, Speed test and Logs. Right, a narrower panel: what the server is doing
(loading, reading the prompt, writing, idle), uptime, the endpoint's addresses, speeds, the cards, the answer being
written and the newest log lines. Everything set here is saved and comes back next time.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import (Button, DataTable, Footer, Header, Input, Label, ProgressBar, RichLog, Select, Sparkline, Static,
                             Switch, TabbedContent, TabPane)

from . import NAME, __version__
from . import bench as B
from . import gguf_scan as G
from . import hardware as H
from . import plan as P
from . import prepare as PR
from . import runner as R
from . import settings as S

STATE_STYLE = {"offline": ("OFFLINE", "grey50"), "preparing": ("PREPARING", "cyan"), "loading": ("LOADING", "yellow"),
               "idle": ("READY", "green"), "reading": ("READING PROMPT", "magenta"), "generating": ("STREAMING", "bold green"),
               "unloaded": ("UNLOADED", "grey62"), "stopping": ("STOPPING", "yellow"), "failed": ("FAILED", "bold red")}

CONTEXT_CHOICES = [("auto: the largest that keeps the model on the cards", 0)] + [(f"{c // 1024}K tokens", c) for c in S.CONTEXTS]
KV_CHOICES = [("int8 - same quality as fp16, half the memory (default)", "int8"), ("fp16 - full precision", "fp16"),
              ("k8v4 - 8-bit keys, 4-bit values", "k8v4"), ("q4_0 - 4-bit, most context", "q4_0")]
PROFILE_CHOICES = [("single - the fastest single answer", "single"), ("multi - several answers at once, most tokens in total", "multi")]
MTP_CHOICES = [("on - draft layer always on", "on"), ("auto - the engine decides at start", "auto"), ("off", "off")]
MTP_SOURCE_CHOICES = [("auto - the model's own block, else a sidecar file, else Qwen's", "auto"), ("the model's own block", "in-file"),
                      ("an MTP sidecar .gguf beside the model", "sidecar"), ("Qwen's base model (as Strata's setup)", "qwen-base")]
EFFORT_CHOICES = [("off - no thinking", "off"), ("low", "low"), ("high (default)", "high"), ("xhigh", "xhigh")]
HOST_CHOICES = [("every network - http://<this computer>:PORT/v1", "0.0.0.0"), ("this computer only - 127.0.0.1", "127.0.0.1")]
VISION_CHOICES = [("CPU - leaves the cards to the model (default)", "cpu"), ("GPU - faster pictures, uses video memory", "gpu")]

# (field, label, kind, extra) - kind: text | int | float | opt_int | opt_float | switch | select
FORM = [
    ("Models", [
        ("models_dir", "Models folder", "text", None),
        ("autostart", "Start the last model when ZipWinner opens", "switch", None),
    ]),
    ("Endpoint", [
        ("host", "Listen on", "select", HOST_CHOICES),
        ("port", "Port", "int", None),
        ("require_api_key", "Require an API key", "switch", None),
        ("api_key", "API key (empty: one is made when needed)", "text", None),
        ("model_alias", "Model id the apps see (empty: from the file's name)", "text", None),
        ("live_tokens", "Show the answer being written in the side panel (read on this computer only)", "switch", None),
    ]),
    ("Context and speed", [
        ("context", "Context", "select", CONTEXT_CHOICES),
        ("kv", "Context memory format (K/V)", "select", KV_CHOICES),
        ("profile", "Speed profile", "select", PROFILE_CHOICES),
        ("parallel", "Requests at once (multi profile, 1-16)", "int", None),
        ("mtp", "Draft layer (MTP, speculative decoding)", "select", MTP_CHOICES),
        ("mtp_source", "Draft layer from", "select", MTP_SOURCE_CHOICES),
        ("mtp_k", "Tokens drafted per step (1-6)", "int", None),
        ("prefill_chunk", "Prompt chunk in tokens (0 = auto)", "int", None),
        ("effort", "Thinking effort for requests that name none", "select", EFFORT_CHOICES),
    ]),
    ("Graphics cards", [
        ("gpus", "Cards to use: 'all' or a list like 0,1", "text", None),
        ("layer_split", "Layer split: 'auto' or the first layer of each later card (e.g. 20)", "text", None),
        ("vram_reserve_mib", "Video memory kept free per card (MiB)", "int", None),
        ("pin_gib", "Locked RAM for the experts in GiB (AMD on Linux; 0 = auto: 2 GiB under the driver's limit)", "int", None),
        ("split_overlap", "Overlap the cards' work (STRATA_SPLIT_OVERLAP)", "switch", None),
        ("hc_persist", "One-kernel hyper-connection read on RX 6000 (STRATA_HC_PERSIST)", "switch", None),
        ("pipeline_windows", "Pipeline windows across the cards (experimental on RX 6000)", "switch", None),
    ]),
    ("Pictures (vision)", [
        ("vision", "Read pictures (needs an mmproj file beside the model)", "switch", None),
        ("vision_device", "Picture reader runs on", "select", VISION_CHOICES),
        ("vision_tokens", "Tokens per picture (0 = the reader's default)", "int", None),
        ("mmproj", "mmproj file (empty: the best one found beside the model)", "text", None),
    ]),
    ("Sampling (empty: the model's own, read from the GGUF)", [
        ("temperature", "Temperature", "opt_float", None),
        ("top_p", "Top-p", "opt_float", None),
        ("top_k", "Top-k (1-64)", "opt_int", None),
        ("min_p", "Min-p", "opt_float", None),
        ("presence_penalty", "Presence penalty", "opt_float", None),
        ("repetition_penalty", "Repetition penalty", "opt_float", None),
        ("chat_template", "Chat template: empty = the GGUF's own, name:<x> = a named one in the GGUF, or a .jinja file", "text", None),
    ]),
    ("Advanced", [
        ("extra_args", "More engine options, as typed (e.g. --kv-resident 32768)", "text", None),
        ("extra_env", "More environment, NAME=value separated by spaces", "text", None),
    ]),
    ("Screen", [
        ("show_thinking", "Show the model's thinking in the live output", "switch", None),
        ("log_lines", "Log lines kept on screen (50-5000)", "int", None),
        ("refresh_s", "Refresh every (seconds, 0.1-5)", "float", None),
    ]),
]


def fmt_s(s: float | None) -> str:
    if s is None:
        return "-"
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def bar(frac: float | None, width: int = 16) -> str:
    if frac is None:
        return "?" * 0 + "·" * width
    n = max(0, min(width, round(frac * width)))
    return "█" * n + "░" * (width - n)


def theme_of(name: str, colors: dict) -> Theme:
    keys = {k: v for k, v in colors.items() if k in S.THEME_KEYS}
    return Theme(name=name, dark=bool(colors.get("dark", True)), **keys)


class StatusPanel(Vertical):
    """The right side: state, uptime, addresses, speeds, cards, live output, newest log lines."""

    def compose(self) -> ComposeResult:
        yield Static(id="st-state")
        yield Static(id="st-endpoint")
        yield Label("", id="st-progress-label")
        yield ProgressBar(total=100, show_eta=False, id="st-progress")
        yield Static(id="st-speeds")
        yield Sparkline([0.0], id="st-spark")
        yield Static(id="st-gpus")
        yield Label("Live output", classes="st-title")
        yield RichLog(id="st-stream", wrap=True, markup=False, max_lines=400, min_width=20)
        yield Label("Log", classes="st-title")
        yield RichLog(id="st-log", wrap=True, markup=False, max_lines=300, min_width=20)


class ZipWinnerApp(App):
    TITLE = NAME
    SUB_TITLE = "Qwen4-35B-A3B on Strata"
    CSS = """
    #main { height: 1fr; }
    #left { width: 2fr; min-width: 60; }
    #right { width: 1fr; min-width: 40; max-width: 64; border-left: tall $primary; padding: 0 1; }
    #st-state { height: auto; padding: 1 0 0 0; }
    #st-endpoint { height: auto; color: $text-muted; }
    #st-progress { width: 100%; }
    #st-progress-label { height: 1; color: $accent; }
    #st-speeds { height: auto; }
    #st-spark { height: 3; margin: 0 0 1 0; }
    #st-gpus { height: auto; }
    .st-title { color: $primary; text-style: bold; margin-top: 1; }
    #st-stream { height: 1fr; min-height: 6; border: round $panel; }
    #st-log { height: 10; border: round $panel; }
    #models-table { height: 1fr; min-height: 8; }
    #model-info { height: auto; max-height: 14; padding: 0 1; border: round $panel; }
    .actions { height: auto; padding: 1 0 0 0; }
    .actions Button { margin: 0 1 0 0; }
    #prep-steps { height: auto; padding: 0 1; }
    .form-group { color: $primary; text-style: bold; margin: 1 0 0 0; }
    .form-row { height: auto; margin: 0 0 0 1; }
    .form-row Label { width: 46; padding: 1 1 0 0; }
    .form-row Input, .form-row Select { width: 1fr; }
    .form-row Switch { margin: 0 0 0 0; }
    #settings-problems { color: $warning; height: auto; }
    #theme-row Label, .theme-row Label { width: 14; padding: 1 1 0 0; }
    .theme-row { height: auto; }
    .theme-row Input { width: 24; }
    #plan-text, #bench-text { padding: 0 1; }
    #full-log { height: 1fr; }
    """
    BINDINGS = [
        Binding("s", "toggle_server", "Start/Stop"),
        Binding("p", "prepare_only", "Prepare"),
        Binding("b", "bench", "Speed test"),
        Binding("r", "rescan", "Rescan"),
        Binding("t", "next_theme", "Theme"),
        Binding("ctrl+s", "save_settings", "Save settings"),
        Binding("q", "quit_app", "Quit"),
    ]

    def __init__(self, *, settings_path: Path | None = None, machine: H.Machine | None = None, autostart: bool | None = None):
        super().__init__()
        self.settings_path = settings_path
        self.settings = S.load(settings_path)
        self.machine = machine
        self.found: G.Scan | None = None
        self.model: G.Model | None = None
        self.plan: P.Plan | None = None
        self.server: R.ServerProcess | None = None
        self.api: R.Api | None = None
        self.engine_tail: R.LogTail | None = None
        self.phase = "offline"
        self.cancel = threading.Event()
        self.quit_event = threading.Event()
        self.tok_history: list[float] = []
        self.prep_rows: dict[str, str] = {}
        self.vram_before: float | None = None
        self.load_started: float | None = None
        self.last_record_id: str | None = None
        self.last_output_len = 0
        self.autostart = self.settings.autostart if autostart is None else autostart
        self.bench_running = False
        self.run_cfg: dict = {}                  # the run config the server was started with
        self.pin_retry: int | None = None        # the locked-RAM value of this start's second try (saved once it is ready)

    # ------------------------------------------------------------------------------------------ layout
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main"):
            with Vertical(id="left"):
                with TabbedContent(initial="tab-models", id="tabs"):
                    with TabPane("Models", id="tab-models"):
                        yield DataTable(id="models-table", cursor_type="row", zebra_stripes=True)
                        yield Static(id="model-info")
                        with Horizontal(classes="actions"):
                            yield Button("Start", id="btn-start", variant="success")
                            yield Button("Stop", id="btn-stop", variant="error")
                            yield Button("Prepare only", id="btn-prepare")
                            yield Button("Speed test", id="btn-bench", variant="primary")
                            yield Button("Rescan", id="btn-rescan")
                        yield Static(id="prep-steps")
                    with TabPane("Plan", id="tab-plan"):
                        with VerticalScroll():
                            yield Static(id="plan-text")
                    with TabPane("Settings", id="tab-settings"):
                        with VerticalScroll(id="settings-scroll"):
                            yield Static(id="settings-problems")
                            for group, rows in FORM:
                                yield Label(group, classes="form-group")
                                for name, label, kind, extra in rows:
                                    if name == "models_dir":
                                        label = f"Models folder (empty: {S.default_models_dir()})"
                                    with Horizontal(classes="form-row"):
                                        yield Label(label)
                                        yield self._field_widget(name, kind, extra)
                            with Horizontal(classes="actions"):
                                yield Button("Save settings", id="btn-save", variant="success")
                                yield Button("Undo changes", id="btn-revert")
                                yield Button("Defaults", id="btn-defaults", variant="warning")
                    with TabPane("Themes", id="tab-themes"):
                        with VerticalScroll():
                            with Horizontal(classes="theme-row"):
                                yield Label("Theme")
                                ours = list(S.BUILTIN_THEMES) + sorted(S.user_themes())
                                yield Select([(n, n) for n in ours], id="theme-select", allow_blank=False,
                                             value=self.settings.theme if self.settings.theme in ours else ours[0])
                            yield Label("Edit colours (#rrggbb), then preview or save under a new name", classes="form-group")
                            with Horizontal(classes="theme-row"):
                                yield Label("Name")
                                yield Input(placeholder="my-theme", id="theme-name")
                                yield Label("Dark")
                                yield Switch(value=True, id="theme-dark")
                            for k in S.THEME_KEYS:
                                with Horizontal(classes="theme-row"):
                                    yield Label(k)
                                    yield Input(id=f"theme-{k}", placeholder="#000000")
                            with Horizontal(classes="actions"):
                                yield Button("Preview", id="btn-theme-preview")
                                yield Button("Save theme", id="btn-theme-save", variant="success")
                                yield Button("Delete theme", id="btn-theme-delete", variant="error")
                    with TabPane("Speed test", id="tab-bench"):
                        with VerticalScroll():
                            yield Static("Runs real requests against the endpoint (thinking off): the time to the first token, output tokens "
                                         "per second, prompt reading speed, and with the multi profile several answers at once.\n"
                                         "Start a model first, then press Speed test (or b).", id="bench-help")
                            yield Static(id="bench-text")
                    with TabPane("Logs", id="tab-logs"):
                        yield RichLog(id="full-log", wrap=True, markup=False, max_lines=self.settings.log_lines)
            yield StatusPanel(id="right")
        yield Footer()

    def _field_widget(self, name: str, kind: str, extra):
        value = getattr(self.settings, name)
        wid = f"f-{name}"
        if kind == "switch":
            return Switch(value=bool(value), id=wid)
        if kind == "select":
            values = [v for _, v in extra]
            return Select([(label, v) for label, v in extra], value=value if value in values else values[0], allow_blank=False, id=wid)
        text = "" if value is None else str(value)
        return Input(value=text, id=wid)

    # ------------------------------------------------------------------------------------------ start
    def on_mount(self) -> None:
        self._register_themes()
        self._apply_theme(self.settings.theme, save=False)
        table = self.query_one("#models-table", DataTable)
        table.add_columns("Model", "Quant", "Size", "Context", "Pictures", "Draft", "Status")
        self.log_line("zipwinner", f"{NAME} {__version__}; settings: {S.settings_path() if self.settings_path is None else self.settings_path}")
        for p in self.settings.problems:
            self.log_line("zipwinner", p, "warn")
        self.query_one("#st-progress", ProgressBar).display = False
        self._render_state()
        self.detect_and_scan()
        threading.Thread(target=self._poll_loop, daemon=True, name="zipwinner-poll").start()

    @work(thread=True, exclusive=True, group="scan")
    def detect_and_scan(self) -> None:
        if self.machine is None:
            self.machine = H.detect()
        found = G.scan(self.settings.models_path())
        self.call_from_thread(self._show_scan, found)

    def _show_scan(self, found: G.Scan) -> None:
        self.found = found
        m = self.machine
        self.log_line("zipwinner", "this computer: " + (m.summary() if m else "?"))
        for p in (m.problems if m else []):
            self.log_line("zipwinner", p, "error")
        for n in (m.notes if m else []):
            self.log_line("zipwinner", n)
        for p in found.problems:
            self.log_line("zipwinner", p, "warn")
        table = self.query_one("#models-table", DataTable)
        table.clear()
        for model in found.models:
            ctx = f"{model.context_length // 1024}K" if model.context_length else "?"
            pics = model.mmproj[0].path.name if model.mmproj else "no mmproj"
            draft = P.mtp_source_of(model, self.settings.mtp_source) if self.settings.mtp_source != "qwen-base" else None
            draft = draft or "Qwen base"
            status = "ready" if model.supported else "not supported"
            table.add_row(model.title, model.quant, G.human_bytes(model.total_bytes), ctx, pics, draft, status, key=model.key)
        if not found.models:
            self.query_one("#model-info", Static).update(
                f"No model in {found.folder}.\nPut the model's .gguf file(s) there (with its mmproj-*.gguf for pictures) and press "
                "Rescan (r). Download from https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF")
            self.model = None
            self.plan = None
            self._show_plan()
            return
        pick = found.by_key(self.settings.model) or next((x for x in found.models if x.supported), found.models[0])
        for i, model in enumerate(found.models):
            if model.key == pick.key:
                table.move_cursor(row=i)
        self.select_model(pick)
        if self.autostart and pick.supported and self.server is None:
            self.autostart = False
            self.action_start()

    def select_model(self, model: G.Model) -> None:
        self.model = model
        if self.settings.model != model.key:
            self.settings.model = model.key
            self._save_settings_quietly()
        self.replan()

    def replan(self) -> None:
        if self.model is None or self.machine is None:
            self.plan = None
        else:
            self.plan = P.make_plan(self.model, self.machine, self.settings, models_dir=self.settings.models_path())
        self._show_model()
        self._show_plan()
        self._render_state()

    @on(DataTable.RowHighlighted, "#models-table")
    def _row(self, event: DataTable.RowHighlighted) -> None:
        if self.found is None or event.row_key is None:
            return
        m = self.found.by_key(str(event.row_key.value))
        if m is not None and (self.model is None or m.key != self.model.key):
            self.select_model(m)

    def _show_model(self) -> None:
        box = self.query_one("#model-info", Static)
        m = self.model
        if m is None:
            return
        t = Text()
        t.append(f"{m.title}\n", style="bold")
        t.append(f"{len(m.files)} file(s), {G.human_bytes(m.total_bytes)}; trunk on the cards {G.human_bytes(m.trunk_bytes)}, "
                 f"PLE table in RAM {G.human_bytes(m.ple_bytes)}\n")
        t.append(f"Architecture {m.head.arch}, {m.head.block_count} blocks, {m.head.expert_count} experts "
                 f"(top {m.head.expert_used_count}), trained context {m.context_length or '?'}\n")
        t.append("Chat template: " + ("from the GGUF" if m.chat_template else "none in the GGUF") +
                 (f" (+{len(m.head.chat_templates)} named)" if m.head.chat_templates else "") + "\n")
        samp = m.sampling()
        t.append(f"Sampling: {', '.join(f'{k} {v}' for k, v in samp.items())} - from {m.sampling_source()}\n" if samp else
                 "Sampling: none in the file (the server uses the model card's)\n")
        t.append("Pictures: " + (", ".join(i.path.name for i in m.mmproj) if m.mmproj else "no mmproj file beside it") + "\n")
        if not m.supported:
            t.append(f"Not supported: {m.reason}\n", style="bold red")
        if m.missing:
            t.append(f"Missing parts: {', '.join(m.missing)}\n", style="red")
        box.update(t)

    def _show_plan(self) -> None:
        box = self.query_one("#plan-text", Static)
        pl = self.plan
        t = Text()
        if self.machine is not None:
            t.append("This computer\n", style="bold underline")
            t.append(self.machine.summary() + "\n\n")
        if pl is None:
            t.append("Choose a model on the Models tab.")
            box.update(t)
            return
        t.append("Launch plan (estimates; the engine measures the cards itself when it starts)\n", style="bold underline")
        for line in P.describe(pl):
            t.append("  " + line + "\n")
        t.append("\nEndpoint\n", style="bold underline")
        for url in self.endpoint_urls():
            t.append(f"  {url}\n")
        for title, items, style in (("Notes", pl.notes, ""), ("Warnings", pl.warnings, "yellow"), ("Cannot start", pl.blockers, "bold red")):
            if items:
                t.append(f"\n{title}\n", style="bold underline")
                for x in items:
                    t.append(f"  - {x}\n", style=style)
        t.append("\nSpeed: 200 tokens per second for one answer is not expected on two RX 6800 (they read about 512 GB/s each);"
                 " the multi profile gives more tokens per second in total. Use the Speed test to measure this computer.\n",
                 style="italic")
        box.update(t)

    def endpoint_urls(self) -> list[str]:
        port = self.settings.port
        urls = []
        if self.settings.host in ("0.0.0.0", "::", ""):
            urls += [f"http://{ip}:{port}/v1" for ip in H.lan_addresses()]
        urls.append(f"http://127.0.0.1:{port}/v1")
        return urls

    # ------------------------------------------------------------------------------------------ logs
    def log_line(self, source: str, text: str, level: str = "info") -> None:
        style = {"error": "bold red", "warn": "yellow", "ok": "green"}.get(level, "")
        stamp = time.strftime("%H:%M:%S")
        line = Text(f"{stamp} {source[:6]:<6} ", style="dim")
        line.append(text, style=style)
        try:
            self.query_one("#full-log", RichLog).write(line)
            self.query_one("#st-log", RichLog).write(Text(text, style=style or "dim"))
        except Exception:  # noqa: BLE001 - before the screen is up
            pass

    def _server_line(self, line: R.Line) -> None:
        try:
            self.call_from_thread(self.log_line, line.source, line.text, line.level)
        except RuntimeError:
            pass

    # ------------------------------------------------------------------------------------------ actions
    @on(Button.Pressed, "#btn-start")
    def action_start(self) -> None:
        if self.server is not None and self.server.running():
            self.notify("The server is already running.")
            return
        if self.phase in ("preparing", "loading"):
            return
        if self.plan is None:
            self.notify("Choose a model first.", severity="warning")
            return
        if self.plan.blockers:
            self.notify(self.plan.blockers[0], severity="error", timeout=10)
            return
        self.cancel.clear()
        self._run_prepare(start=True)

    @on(Button.Pressed, "#btn-prepare")
    def action_prepare_only(self) -> None:
        if self.phase in ("preparing", "loading") or self.plan is None:
            return
        if self.plan.blockers:
            self.notify(self.plan.blockers[0], severity="error", timeout=10)
            return
        self.cancel.clear()
        self._run_prepare(start=False)

    @on(Button.Pressed, "#btn-stop")
    def action_stop(self) -> None:
        if self.phase == "preparing":
            self.cancel.set()
            self.notify("Stopping the preparation ...")
            return
        if self.server is None or not self.server.running():
            return
        self._stop_server()

    def action_toggle_server(self) -> None:
        if (self.server is not None and self.server.running()) or self.phase == "preparing":
            self.action_stop()
        else:
            self.action_start()

    @on(Button.Pressed, "#btn-rescan")
    def action_rescan(self) -> None:
        self.machine = None
        self.detect_and_scan()

    @work(thread=True, exclusive=True, group="server")
    def _stop_server(self) -> None:
        srv = self.server
        if srv is None:
            return
        self.call_from_thread(self._set_phase, "stopping")
        srv.stop()
        self.call_from_thread(self._set_phase, "offline")
        self.call_from_thread(self.log_line, "zipwinner", "the server is stopped; the cards' memory is free again", "ok")

    @work(thread=True, exclusive=True, group="server")
    def _run_prepare(self, start: bool) -> None:
        plan, settings, machine = self.plan, self.settings, self.machine
        if settings.require_api_key and not settings.api_key:
            settings.api_key = P.new_key()
            self.call_from_thread(self._save_settings_quietly)
            self.call_from_thread(self.log_line, "zipwinner", f"API key made: {settings.api_key} (Settings > Endpoint)", "ok")
        self.call_from_thread(self._set_phase, "preparing")
        self.prep_rows = {s: "waiting" for s in PR.STEPS}
        self.call_from_thread(self._render_prep)

        def emit(ev: PR.Event) -> None:
            if ev.pct is not None:
                self.prep_rows[ev.step] = f"{ev.pct:.0f}%"
                self.call_from_thread(self._set_progress, f"Preparing: {ev.step}", ev.pct)
            if ev.level == "ok":
                self.prep_rows[ev.step] = "done"
            elif ev.level == "warn":
                self.prep_rows[ev.step] = "warning"
            if ev.text:
                self.call_from_thread(self.log_line, "prepare", ev.text, ev.level)
            self.call_from_thread(self._render_prep)

        try:
            prepared = PR.prepare(plan, settings, machine, models_dir=settings.models_path(), emit=emit, cancel=self.cancel)
        except PR.Stopped:
            self.call_from_thread(self._set_phase, "offline")
            self.call_from_thread(self.log_line, "zipwinner", "preparation stopped", "warn")
            return
        except PR.PrepareError as e:
            self.call_from_thread(self._set_phase, "failed")
            self.call_from_thread(self.log_line, "zipwinner", f"could not prepare the model: {e}", "error")
            self.call_from_thread(self.notify, f"Could not prepare the model: {e}", severity="error", timeout=15)
            return
        except Exception as e:  # noqa: BLE001 - shown, never a crash of the screen
            self.call_from_thread(self._set_phase, "failed")
            self.call_from_thread(self.log_line, "zipwinner", f"preparation failed: {type(e).__name__}: {e}", "error")
            return
        if not start:
            self.call_from_thread(self._set_phase, "offline")
            self.call_from_thread(self.notify, "The model is prepared. Press Start (s) to serve it.")
            return
        cfg = prepared.config
        self.run_cfg = dict(cfg or {})
        self.pin_retry = None
        logs = S.data_dir() / "logs"
        self.server = R.ServerProcess(prepared.config_path, host=settings.host, port=settings.port, log_path=logs / "server.log",
                                      on_line=self._server_line)
        self.api = R.Api(settings.port, cfg.get("api_key"))
        self.engine_tail = R.LogTail(Path(cfg["log"]) if cfg.get("log") else None)
        self.vram_before = self._vram_used_gib()
        self.load_started = time.time()
        self.tok_history = []
        self.call_from_thread(self._set_phase, "loading")
        self.call_from_thread(self.log_line, "zipwinner", "starting the server: " + " ".join(self.server.command()))
        try:
            self.server.start()
        except OSError as e:
            self.call_from_thread(self._set_phase, "failed")
            self.call_from_thread(self.log_line, "zipwinner", f"the server could not start: {e}", "error")

    def _retry_pin(self, srv: R.ServerProcess) -> bool:
        """The start ended because the graphics driver gave the engine no more page-locked RAM: start once more with less of the
        expert arena locked (runner.safer_pin).  False: not that failure, already tried, or nothing lower to try."""
        if self.pin_retry is not None or self.cancel.is_set():
            return False
        # (no wait for the reader thread here: "failed" is set after its last line is read, and it may be waiting on this thread)
        log = Path(self.run_cfg["log"]) if self.run_cfg.get("log") else None
        since = self.engine_tail.start if self.engine_tail is not None else 0
        before = R.pin_of(self.run_cfg)
        gib = R.safer_pin(R.recent_text(srv, log, since), before, getattr(self.machine, "pin_limit_gib", 0.0) or 0.0)
        if gib is None:
            return False
        try:
            self.run_cfg = R.set_config_env(srv.config_path, {"STRATA_ARENA_PIN_GIB": gib, "STRATA_PIN_RESERVE_MIB": P.PIN_RESERVE_MIB})
        except (OSError, ValueError) as e:
            self.log_line("zipwinner", f"could not change the run config for a second try: {e}", "error")
            return False
        self.pin_retry = gib
        self.log_line("zipwinner", f"the graphics driver gave the engine no more locked RAM: starting again with {gib} GiB of the experts "
                                   f"locked (was {f'{before} GiB' if before else 'all of them'})", "warn")
        self.engine_tail = R.LogTail(log)
        self.vram_before = self._vram_used_gib()
        self.load_started = time.time()
        self._set_phase("loading")
        try:
            srv.start()
        except OSError as e:
            self._set_phase("failed")
            self.log_line("zipwinner", f"the server could not start: {e}", "error")
        return True

    def _keep_pin(self, gib: int) -> None:
        """A second try with less locked RAM worked: keep that value (Settings > Graphics cards), so the next start needs no retry."""
        self.pin_retry = 0
        self.settings.pin_gib = int(gib)
        self._save_settings_quietly()
        self.replan()
        self.log_line("zipwinner", f"saved: {gib} GiB of locked RAM for the experts from now on (Settings > Graphics cards; 0 = auto)", "ok")

    def _vram_used_gib(self) -> float | None:
        if self.plan is None:
            return None
        reads = H.live(self.plan.cards, amd=any(c.vendor == "amd" for c in self.plan.cards))
        used = [r.get("mem_used") for r in reads if r.get("mem_used") is not None]
        return sum(used) / (1 << 30) if used else None

    # ------------------------------------------------------------------------------------------ the side panel
    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        bar_ = self.query_one("#st-progress", ProgressBar)
        bar_.display = phase in ("preparing", "loading", "reading")
        if phase not in ("preparing", "loading", "reading"):
            self.query_one("#st-progress-label", Label).update("")
        self._render_state()

    def _set_progress(self, label: str, pct: float | None) -> None:
        self.query_one("#st-progress-label", Label).update(label)
        bar_ = self.query_one("#st-progress", ProgressBar)
        bar_.display = True
        if pct is None:
            bar_.update(total=None)
        else:
            bar_.update(total=100, progress=max(0.0, min(100.0, pct)))

    def _render_prep(self) -> None:
        t = Text()
        if self.prep_rows:
            t.append("Preparation: ", style="bold")
            for step in PR.STEPS:
                st = self.prep_rows.get(step, "")
                style = {"done": "green", "warning": "yellow", "waiting": "dim"}.get(st, "cyan")
                t.append(f"{step} ", style="bold")
                t.append(f"[{st}]  ", style=style)
        self.query_one("#prep-steps", Static).update(t)

    def _render_state(self, snap: R.Snapshot | None = None) -> None:
        word, style = STATE_STYLE.get(self.phase, (self.phase.upper(), "white"))
        t = Text()
        t.append("● ", style=style)
        t.append(word, style=f"bold {style}")
        if self.model is not None:
            t.append(f"\n{self.model.title}", style="bold")
        if self.server is not None and self.server.running():
            up = self.server.uptime_s()
            if up is not None:
                t.append(f"\nUptime {fmt_s(up)}")
            elif self.load_started:
                t.append(f"\nLoading for {fmt_s(time.time() - self.load_started)}")
        self.query_one("#st-state", Static).update(t)
        e = Text()
        if self.server is not None and self.server.running():
            for url in self.endpoint_urls()[:3]:
                e.append(url + "\n")
            e.append("LM Studio: /api/v0  ·  OpenAI: /v1", style="dim")
        else:
            e.append(f"Endpoint when started: {self.endpoint_urls()[0]}", style="dim")
        self.query_one("#st-endpoint", Static).update(e)

    def _poll_loop(self) -> None:
        while not self.quit_event.is_set():
            try:
                self._poll_once()
            except Exception as e:  # noqa: BLE001 - the panel keeps going
                try:
                    self.call_from_thread(self.log_line, "zipwinner", f"panel: {type(e).__name__}: {e}", "warn")
                except RuntimeError:
                    return
            self.quit_event.wait(max(0.1, float(self.settings.refresh_s)))

    def _poll_once(self) -> None:
        srv = self.server
        lines = self.engine_tail.read() if self.engine_tail is not None else []
        snap = None
        gpus = None
        if srv is not None and srv.running() and srv.ready() and self.api is not None:
            snap = self.api.snapshot(with_text=self.settings.live_tokens)
        elif srv is not None and srv.running() and self.plan is not None:
            gpus = H.live(self.plan.cards, amd=any(c.vendor == "amd" for c in self.plan.cards))
        try:
            self.call_from_thread(self._apply_poll, snap, gpus, lines)
        except RuntimeError:
            self.quit_event.set()

    def _apply_poll(self, snap: R.Snapshot | None, gpus: list | None, engine_lines: list) -> None:
        for line in engine_lines[-50:]:
            self.log_line("engine", line, R.level_of(line))
        srv = self.server
        if srv is not None and srv.state == "failed" and self.phase not in ("failed", "offline"):
            if not self._retry_pin(srv):
                self._set_phase("failed")
                self.notify("The server stopped. The Logs tab has its last lines.", severity="error", timeout=15)
        elif srv is not None and srv.state == "stopped" and self.phase not in ("offline", "stopping"):
            self._set_phase("offline")
        if self.phase == "loading" and srv is not None:
            if srv.ready():
                self.log_line("zipwinner", "the model is loaded; the endpoint answers at " + ", ".join(self.endpoint_urls()), "ok")
                self.notify("Ready: " + self.endpoint_urls()[0])
                self._set_phase("idle")
                if self.pin_retry:
                    self._keep_pin(self.pin_retry)
            else:
                frac = R.load_fraction(engine_lines) if engine_lines else None
                vram_now = sum((g.get("mem_used") or 0) for g in (gpus or [])) / (1 << 30) if gpus else None
                if frac is None and vram_now is not None and self.vram_before is not None and self.plan is not None:
                    frac = R.vram_fraction(vram_now, self.vram_before, max(1.0, self.plan.vram_need_gib - 1.0))
                label = f"Loading the model ... {fmt_s(time.time() - (self.load_started or time.time()))}"
                if vram_now is not None:
                    label += f"  ({vram_now:.1f} GiB on the cards)"
                self._set_progress(label, None if frac is None else frac * 100)
                self._render_gpus(gpus)
        if snap is not None and snap.ok:
            self._apply_snapshot(snap)
        self._render_state()

    def _apply_snapshot(self, snap: R.Snapshot) -> None:
        live = snap.metrics.get("live") or {}
        state = snap.state
        if self.phase not in ("stopping", "failed"):
            self.phase = {"reading": "reading", "generating": "generating", "unloaded": "unloaded"}.get(state, "idle")
        if state == "reading" and live.get("prompt_total"):
            read, total = live.get("prompt_read") or 0, live.get("prompt_total") or 1
            self._set_progress(f"Reading the prompt: {read:,} of {total:,} tokens", 100.0 * read / max(1, total))
        elif state != "reading":
            self.query_one("#st-progress", ProgressBar).display = False
            self.query_one("#st-progress-label", Label).update("")
        tok_s = live.get("tok_s")
        if state == "generating" and tok_s:
            self.tok_history = (self.tok_history + [float(tok_s)])[-120:]
            self.query_one("#st-spark", Sparkline).data = self.tok_history
        totals = snap.metrics.get("totals") or {}
        last = (snap.metrics.get("requests") or [{}])[0] if snap.metrics.get("requests") else {}
        t = Text()
        if state == "generating":
            t.append(f"{tok_s or 0:.1f} tok/s now", style="bold green")
            if live.get("tok_s_mean"):
                t.append(f"  ·  {live['tok_s_mean']:.1f} mean")
            t.append(f"\n{live.get('generated') or 0:,} tokens written ({live.get('phase') or 'answering'})")
            if live.get("running"):
                n = live["running"]
                t.append(f"\n{n} request{'s' if n != 1 else ''} running" + (f", {live.get('queued')} waiting" if live.get("queued") else ""))
        elif state == "reading":
            pf = live.get("prefill_tok_s_mean")
            t.append("Reading the prompt" + (f" at {pf:.0f} tok/s" if pf else ""), style="magenta")
        else:
            t.append("Idle - waiting for a request", style="dim")
        if last:
            t.append("\nLast answer: ", style="dim")
            parts = []
            if last.get("decode_tok_s"):
                parts.append(f"{float(last['decode_tok_s']):.1f} tok/s")
            read, ms = last.get("prompt_read"), last.get("prompt_ms")
            if read and ms:
                parts.append(f"prompt {read / (ms / 1000):.0f} tok/s")
            if last.get("first_engine_token_s") is not None:
                parts.append(f"first token {float(last['first_engine_token_s']):.2f} s")
            if last.get("output_tokens"):
                parts.append(f"{last['output_tokens']} tokens")
            t.append(", ".join(parts) or "-", style="dim")
        offered, accepted = totals.get("drafts_offered") or 0, totals.get("drafts_accepted") or 0
        if offered:
            t.append(f"\nDraft layer: {100.0 * accepted / offered:.0f}% of {offered:,} guesses accepted", style="cyan")
        if totals.get("requests"):
            t.append(f"\n{totals['requests']:,} requests, {totals.get('output_tokens', 0):,} tokens written since start", style="dim")
        self.query_one("#st-speeds", Static).update(t)
        hw = snap.metrics.get("hardware") or {}
        cards = hw.get("gpus")
        if not cards and hw.get("gpu_mem_total"):
            cards = [{"index": 0, "util": hw.get("gpu_util"), "mem_used": hw.get("gpu_mem_used"), "mem_total": hw.get("gpu_mem_total"),
                      "temp": hw.get("gpu_temp"), "power": hw.get("gpu_power")}]
        self._render_gpus(cards, cpu=hw.get("cpu"), ram=(hw.get("ram_used"), hw.get("ram_total")))
        if snap.current:
            self._render_stream(snap.current)

    def _render_gpus(self, cards: list | None, cpu=None, ram=(None, None)) -> None:
        t = Text()
        for g in cards or []:
            used, total = g.get("mem_used"), g.get("mem_total")
            frac = (used / total) if used is not None and total else None
            t.append(f"GPU {g.get('index')} ", style="bold")
            t.append(bar(frac, 12), style="green" if (frac or 0) < 0.92 else "yellow")
            mem = f" {used / (1 << 30):.1f}/{total / (1 << 30):.0f}G" if used is not None and total else ""
            util = f" {g.get('util'):.0f}%" if g.get("util") is not None else ""
            temp = f" {g.get('temp'):.0f}°C" if g.get("temp") is not None else ""
            t.append(f"{mem}{util}{temp}\n")
        if cpu is not None:
            t.append(f"CPU {cpu:.0f}%", style="dim")
        if ram[0] and ram[1]:
            t.append(f"  RAM {ram[0] / (1 << 30):.0f}/{ram[1] / (1 << 30):.0f} GiB", style="dim")
        self.query_one("#st-gpus", Static).update(t)

    def _render_stream(self, rec: dict) -> None:
        log = self.query_one("#st-stream", RichLog)
        rid = rec.get("id")
        text = rec.get("output") or ""
        thinking = rec.get("reasoning") or ""
        if rid != self.last_record_id:
            self.last_record_id = rid
            self.last_output_len = 0
            log.clear()
            log.write(Text(f"— request {rid} ({rec.get('path') or ''}) —", style="dim"))
            self._shown_thinking = 0
        if self.settings.show_thinking and thinking:
            shown = getattr(self, "_shown_thinking", 0)
            if len(thinking) > shown:
                log.write(Text(thinking[shown:], style="italic dim"))
                self._shown_thinking = len(thinking)
        if len(text) > self.last_output_len:
            log.write(Text(text[self.last_output_len:]))
            self.last_output_len = len(text)

    # ------------------------------------------------------------------------------------------ speed test
    @on(Button.Pressed, "#btn-bench")
    def action_bench(self) -> None:
        if self.server is None or not self.server.ready():
            self.notify("Start a model first: the speed test runs against the endpoint.", severity="warning")
            return
        if self.bench_running:
            return
        self.query_one("#tabs", TabbedContent).active = "tab-bench"
        self._run_bench()

    @work(thread=True, exclusive=True, group="bench")
    def _run_bench(self) -> None:
        self.bench_running = True
        lines: list[str] = []

        def emit(text: str) -> None:
            lines.append(text)
            self.call_from_thread(self.query_one("#bench-text", Static).update, "\n".join(lines))
            self.call_from_thread(self.log_line, "bench", text)

        try:
            key = self.api.key if self.api else None
            model = (self.server and P._alias(self.model, self.settings)) or "default"
            slots = self.plan.slots if self.plan else 1
            res = B.run_bench(f"http://127.0.0.1:{self.settings.port}", key, model, slots=slots, emit=emit, cancel=self.cancel)
            out = S.data_dir() / "bench"
            out.mkdir(parents=True, exist_ok=True)
            path = out / time.strftime("bench-%Y%m%d-%H%M%S.json")
            path.write_text(json.dumps({"model": self.model.key if self.model else None, "settings": self.settings.to_json(),
                                        "result": res.to_json()}, indent=1), encoding="utf-8")
            lines += ["", "Result (measured on this computer):", *res.summary(), f"Saved: {path}"]
            self.call_from_thread(self.query_one("#bench-text", Static).update, "\n".join(lines))
            self.call_from_thread(self.notify, (res.summary() or ["no result"])[0], timeout=12)
        finally:
            self.bench_running = False

    # ------------------------------------------------------------------------------------------ settings
    def _form_values(self) -> tuple[dict, list[str]]:
        changes, problems = {}, []
        for _, rows in FORM:
            for name, label, kind, _extra in rows:
                w = self.query_one(f"#f-{name}")
                if kind == "switch":
                    changes[name] = bool(w.value)
                elif kind == "select":
                    changes[name] = w.value
                else:
                    raw = (w.value or "").strip()
                    try:
                        if kind == "int":
                            changes[name] = int(raw or "0")
                        elif kind == "float":
                            changes[name] = float(raw or "0")
                        elif kind == "opt_int":
                            changes[name] = int(raw) if raw else None
                        elif kind == "opt_float":
                            changes[name] = float(raw) if raw else None
                        else:
                            changes[name] = raw
                    except ValueError:
                        problems.append(f"{label}: {raw!r} is not a number")
        return changes, problems

    @on(Button.Pressed, "#btn-save")
    def action_save_settings(self) -> None:
        changes, problems = self._form_values()
        restart = {"host", "port", "require_api_key", "api_key", "model_alias", "context", "kv", "profile", "parallel", "mtp", "mtp_source", "mtp_k",
                   "prefill_chunk", "gpus", "layer_split", "vram_reserve_mib", "pin_gib", "split_overlap", "hc_persist", "pipeline_windows", "vision",
                   "vision_device", "vision_tokens", "mmproj", "temperature", "top_p", "top_k", "min_p", "presence_penalty",
                   "repetition_penalty", "chat_template", "extra_args", "extra_env", "effort"}
        changed = {k for k, v in changes.items() if getattr(self.settings, k) != v}
        problems += S.update(self.settings, **{k: v for k, v in changes.items() if k in changed})
        try:
            path = S.save(self.settings, self.settings_path)
        except OSError as e:
            problems.append(f"the settings could not be saved: {e}")
            path = None
        self.query_one("#settings-problems", Static).update("\n".join(problems))
        if "models_dir" in changed:
            self.detect_and_scan()
        else:
            self.replan()
        if problems:
            self.notify("Some values were not taken (see the top of Settings).", severity="warning", timeout=8)
        elif path is not None:
            msg = "Settings saved."
            if self.server is not None and self.server.running() and changed & restart:
                msg += " Stop and start the model to use them."
            self.notify(msg)
        self._sync_form()

    @on(Button.Pressed, "#btn-revert")
    def _revert(self) -> None:
        self._sync_form()
        self.notify("The form shows the saved settings again.")

    @on(Button.Pressed, "#btn-defaults")
    def _defaults(self) -> None:
        keep = {"models_dir": self.settings.models_dir, "model": self.settings.model, "theme": self.settings.theme}
        self.settings = S.Settings(**keep)
        self._sync_form()
        self.notify("Defaults are in the form; press Save settings to keep them.")

    def _sync_form(self) -> None:
        for _, rows in FORM:
            for name, _label, kind, _extra in rows:
                w = self.query_one(f"#f-{name}")
                value = getattr(self.settings, name)
                if kind == "switch":
                    w.value = bool(value)
                elif kind == "select":
                    w.value = value
                else:
                    w.value = "" if value is None else str(value)

    def _save_settings_quietly(self) -> None:
        try:
            S.save(self.settings, self.settings_path)
        except OSError:
            pass

    # ------------------------------------------------------------------------------------------ themes
    def _register_themes(self) -> None:
        for name, colors in {**S.BUILTIN_THEMES, **S.user_themes()}.items():
            try:
                self.register_theme(theme_of(name, colors))
            except Exception as e:  # noqa: BLE001
                self.log_line("zipwinner", f"theme {name}: {e}", "warn")
        self._fill_theme_select()

    def _fill_theme_select(self) -> None:
        sel = self.query_one("#theme-select", Select)
        names = sorted(self.available_themes)
        ours = [n for n in S.BUILTIN_THEMES] + sorted(S.user_themes())
        ordered = ours + [n for n in names if n not in ours]
        sel.set_options([(n + ("  (yours)" if n in S.user_themes() else ""), n) for n in ordered])
        if self.settings.theme in ordered:
            sel.value = self.settings.theme

    def _apply_theme(self, name: str, save: bool = True) -> None:
        if name not in self.available_themes:
            name = "zipwinner"
        self.theme = name
        if save and self.settings.theme != name:
            self.settings.theme = name
            self._save_settings_quietly()
        self._fill_theme_editor(name)

    def _fill_theme_editor(self, name: str) -> None:
        colors = {**S.BUILTIN_THEMES, **S.user_themes()}.get(name)
        if colors is None:
            th = self.get_theme(name)
            colors = {"dark": getattr(th, "dark", True), **{k: getattr(th, k, None) for k in S.THEME_KEYS}}
        try:
            self.query_one("#theme-name", Input).value = name if name in S.user_themes() else ""
            self.query_one("#theme-dark", Switch).value = bool(colors.get("dark", True))
            for k in S.THEME_KEYS:
                v = colors.get(k)
                self.query_one(f"#theme-{k}", Input).value = str(v) if isinstance(v, str) else ""
        except Exception:  # noqa: BLE001 - before the tab is built
            pass

    @on(Select.Changed, "#theme-select")
    def _theme_picked(self, event: Select.Changed) -> None:
        if isinstance(event.value, str) and event.value != self.theme:
            self._apply_theme(event.value)

    def _editor_colors(self) -> dict:
        out = {"dark": bool(self.query_one("#theme-dark", Switch).value)}
        for k in S.THEME_KEYS:
            v = self.query_one(f"#theme-{k}", Input).value.strip()
            if v:
                out[k] = v
        return out

    @on(Button.Pressed, "#btn-theme-preview")
    def _theme_preview(self) -> None:
        colors, err = S.clean_theme(self._editor_colors())
        if err:
            self.notify(err, severity="error")
            return
        self.register_theme(theme_of("zw-preview", colors))
        self.theme = "zw-preview"

    @on(Button.Pressed, "#btn-theme-save")
    def _theme_save(self) -> None:
        name = self.query_one("#theme-name", Input).value.strip().lower()
        try:
            S.save_theme(name, self._editor_colors())
        except ValueError as e:
            self.notify(str(e), severity="error")
            return
        colors = S.user_themes()[name]
        self.register_theme(theme_of(name, colors))
        self._fill_theme_select()
        self._apply_theme(name)
        self.query_one("#theme-select", Select).value = name
        self.notify(f"Theme {name} saved.")

    @on(Button.Pressed, "#btn-theme-delete")
    def _theme_delete(self) -> None:
        name = self.query_one("#theme-name", Input).value.strip().lower() or self.theme
        if name not in S.user_themes():
            self.notify("Only your own themes can be deleted.", severity="warning")
            return
        S.delete_theme(name)
        try:
            self.unregister_theme(name)
        except Exception:  # noqa: BLE001
            pass
        self._apply_theme("zipwinner")
        self._fill_theme_select()
        self.notify(f"Theme {name} deleted.")

    def action_next_theme(self) -> None:
        names = list(S.BUILTIN_THEMES) + sorted(S.user_themes())
        cur = self.theme if self.theme in names else names[0]
        nxt = names[(names.index(cur) + 1) % len(names)]
        self._apply_theme(nxt)
        try:
            self.query_one("#theme-select", Select).value = nxt
        except Exception:  # noqa: BLE001
            pass
        self.notify(f"Theme: {nxt}")

    # ------------------------------------------------------------------------------------------ quit
    def action_quit_app(self) -> None:
        self.quit_event.set()
        self.cancel.set()
        if self.server is not None and self.server.running():
            self.notify("Stopping the server before quitting ...")
            self._quit_after_stop()
        else:
            self.exit()

    @work(thread=True, exclusive=True, group="quit")
    def _quit_after_stop(self) -> None:
        if self.server is not None:
            self.server.stop()
        self.call_from_thread(self.exit)


def run(**kw) -> int:
    app = ZipWinnerApp(**kw)
    app.run()
    if app.server is not None and app.server.running():      # Ctrl+C past the screen: never leave the engine behind
        app.server.stop()
    return 0

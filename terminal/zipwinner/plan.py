"""The launch plan: which cards, how much context, which speed switches, and the run config the API server starts from.

Everything here is a pure function of (the model, the computer, the settings), so the Settings screen can show the plan
before anything is started, and the tests can check it without a GPU.

Memory numbers are ESTIMATES (the engine measures the cards itself at start and says what it placed where):
  * the cards hold the model's trunk (every tensor except the PLE table, which stays in RAM, and the in-file draft block);
  * each card keeps its reserve, the prompt path's buffers (about 0.75 GiB per 1,024 tokens of prompt chunk, docs/MULTI_GPU.md),
    and its share of the context memory (qwen4_fit.KV_BYTES_PER_TOKEN + the indexer's 1,280 bytes per token);
  * the draft layer's runtime is about 0.9 GiB on one card (qwen4_fit.GGUF_MTP_BYTES).
"""
from __future__ import annotations

import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parent
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import qwen4_family as QF  # noqa: E402
from strata_control import qwen4_fit  # noqa: E402

from . import gguf_scan  # noqa: E402
from .settings import CONTEXTS, Settings  # noqa: E402

GIB = 1 << 30
#: the build serve treats a prepared Qwen4-35B-A3B GGUF as (pictures, the draft layer, --spec handling): serve/qwen4_kind.py "qwen4_build"
GGUF_BUILD = QF.GGUF_BUILD
DISPLAY_EXTRA_MIB = 512            # a card that drives the desktop: this much more kept free (MATE and its compositor; ESTIMATE)
PROMPT_GIB_PER_1K = 0.75           # the prompt path's buffers per card per 1,024-token chunk (1.5 GB at 2,048: docs/MULTI_GPU.md "Limits")
VISION_GPU_GIB = qwen4_fit.VISION_GPU_GIB
LINUX = sys.platform.startswith("linux")
# Page-locked RAM, AMD on Linux.  The engine registers its whole expert arena with the driver until the driver refuses, and keeps no
# headroom there (engine/include/strata/core/pin_budget.hpp: "Linux off", as NVIDIA's Linux driver has no ceiling).  amdgpu has one,
# about half the RAM: on 2x RX 6800 with 64 GB the arena took ~31 GiB and the second card's buffers then got none ("layer split, stage 2:
# verify: mapped staging allocation failed [pinned-memory-exhausted] ... start again with STRATA_ARENA_PIN_GIB=29").  So the arena is
# capped PIN_MARGIN_GIB under the driver's limit (the engine's own advice: what it pinned, less 2) and the engine keeps its Windows
# headroom for the buffers allocated after the arena.
PIN_MARGIN_GIB = 2
PIN_RESERVE_MIB = 640              # STRATA_PIN_RESERVE_MIB: the engine's Windows default (640 MiB held while the arena pins, then given back)
PIN_MIN_GIB = 4


@dataclass
class Paths:
    """Every file ZipWinner prepares for one model, in <models>/.zipwinner/<key>/."""
    root: Path

    @property
    def trunk(self) -> Path:
        return self.root / "trunk40.gguf"

    @property
    def pack(self) -> Path:
        return self.root / "pack"

    @property
    def tokenizer(self) -> Path:
        return self.root / "pack" / "tokenizer"

    @property
    def profile(self) -> Path:
        return self.root / QF.GGUF_PROFILE_FILE

    @property
    def mtp_rt(self) -> Path:
        return self.root / "mtp-rt"

    @property
    def run_config(self) -> Path:
        return self.root / "run.json"

    @property
    def stamp(self) -> Path:
        return self.root / "prepared.json"


def paths_for(model: gguf_scan.Model, models_dir: Path) -> Paths:
    return Paths(Path(models_dir) / ".zipwinner" / model.key)


@dataclass
class Plan:
    model: gguf_scan.Model
    cards: list                      # hardware.Card used, in the order given to the engine
    context: int
    context_auto: bool
    kv: str
    slots: int                       # 1: one answer at a time; N: N requests decode together
    prefill: int
    mtp: str                         # on | auto | off
    mtp_k: int
    mtp_source: str | None           # "in-file" | "sidecar" | "qwen-base" | None
    vision: bool
    mmproj: Path | None
    vision_device: str
    reserve_mib: int
    reserve_later_mib: int | None
    env: dict = field(default_factory=dict)
    extra_args: list = field(default_factory=list)
    sampling: dict = field(default_factory=dict)
    sampling_source: str = ""
    fits: bool = True                # every weight on the cards (the fast case)
    vram_total_gib: float = 0.0
    vram_need_gib: float = 0.0
    pin_gib: int | None = None       # STRATA_ARENA_PIN_GIB: how much of the expert arena is page-locked for the cards (None: no cap)
    pin_limit_gib: float = 0.0       # what the graphics driver lets a program lock (AMD on Linux), 0 = no such limit known
    arena_gib: float = 0.0           # the experts' RAM copy
    ram_need_gib: float = 0.0
    disk_need_gb: float = 0.0
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    blockers: list = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.blockers

    @property
    def per_request_context(self) -> int:
        return self.context // max(1, self.slots)


def kv_gib(ctx: int, kv: str) -> float:
    per = qwen4_fit.KV_BYTES_PER_TOKEN.get(kv, qwen4_fit.KV_BYTES_PER_TOKEN["int8"]) + qwen4_fit.INDEXER_BYTES_PER_TOKEN
    return ctx * per / GIB


def _alias(model: gguf_scan.Model, settings: Settings) -> str:
    if settings.model_alias.strip():
        return settings.model_alias.strip()
    base = (model.head.name or model.head.basename or model.title or model.key)
    out = gguf_scan._slug(f"{base}-{model.quant}") if model.quant and model.quant != "?" and model.quant.lower() not in base.lower() else gguf_scan._slug(base)
    return out


MTP_SOURCE_WORDS = {"in-file": "the model's own block", "sidecar": "the MTP file beside the model", "qwen-base": "Qwen's base model"}


def mtp_source_of(model: gguf_scan.Model, wanted: str = "auto") -> str | None:
    """Where the draft layer comes from: the model's own block, an MTP sidecar GGUF beside it, or (None) neither. `wanted` picks one
    of those that is there ("qwen-base" is never in the folder: make_plan handles it)."""
    have = [s for s, ok in (("in-file", model.has_mtp_block), ("sidecar", bool(model.mtp_sidecars))) if ok]
    if wanted in have:
        return wanted
    return have[0] if have else None


def make_plan(model: gguf_scan.Model, machine, settings: Settings, *, models_dir: Path | None = None) -> Plan:
    """The plan for this model on this computer with these settings.  Never raises: what stops a start is in `blockers`."""
    blockers, warnings, notes = [], [], []
    if not model.supported:
        blockers.append(model.reason)
    cards_all = machine.amd or machine.nvidia
    wanted = settings.gpu_list([c.index for c in cards_all])
    cards = [c for c in cards_all if c.index in wanted]
    problems = list(getattr(machine, "problems", []) or [])
    if not cards and not problems:                       # (a problem already says why there is no card)
        blockers.append("no graphics card to run on")
    blockers += problems
    if machine.nvidia and not machine.amd:
        notes.append("NVIDIA cards: the same engine runs them (CUDA); the speed switches below are tuned for AMD")
    # display cards first, so the last stage (the output head and the draft layer) sits on a card the desktop does not use
    cards = sorted(cards, key=lambda c: (not c.display, c.index))
    n = max(1, len(cards))
    card_gib = min((c.vram_gib for c in cards), default=0.0)
    vram_total = sum(c.vram_gib for c in cards)
    slots = settings.parallel if settings.profile == "multi" else 1
    prefill = settings.prefill_chunk or (2048 if card_gib and card_gib < 20 else 4096)
    base_reserve = settings.vram_reserve_mib
    display_first = bool(cards and cards[0].display)
    display_later = any(c.display for c in cards[1:])
    reserve_first = base_reserve + (DISPLAY_EXTRA_MIB if display_first else 0)
    reserve_later = (base_reserve + DISPLAY_EXTRA_MIB) if display_later else None
    reserves_gib = (reserve_first + (n - 1) * (reserve_later if reserve_later is not None else base_reserve)) / 1024
    work_gib = n * PROMPT_GIB_PER_1K * prefill / 1024
    # the draft layer
    wanted = getattr(settings, "mtp_source", "auto")
    src = mtp_source_of(model, wanted)
    mtp = settings.mtp
    if mtp != "off" and wanted in ("in-file", "sidecar") and src != wanted:
        warnings.append(f"Settings ask for the draft layer from {MTP_SOURCE_WORDS[wanted]}, which this model does not have: "
                        f"{MTP_SOURCE_WORDS[src or 'qwen-base']} is used")
    if mtp != "off" and (src is None or wanted == "qwen-base"):
        src = "qwen-base"
        notes.append("the draft layer (MTP) is Qwen's own Qwen4-35B-A3B's: fetched once (about 5 GB, temporary) and built into a "
                     "0.9 GB runtime, as Strata's setup does; a fine-tune can accept fewer of its guesses than of its own block")
    mtp_gib = qwen4_fit.GGUF_MTP_BYTES / GIB if mtp != "off" else 0.0
    # pictures
    mmproj = None
    if settings.vision:
        if settings.mmproj:
            p = Path(settings.mmproj).expanduser()
            mmproj = p if p.is_file() else None
            if mmproj is None:
                warnings.append(f"the picture reader file {settings.mmproj} is not there: pictures are off")
        elif model.mmproj:
            mmproj = model.mmproj[0].path
        else:
            notes.append("no mmproj file beside the model: pictures are off (put the model's mmproj-*.gguf in its folder to turn them on)")
    vision_gpu = bool(mmproj) and settings.vision_device == "gpu"
    vgpu_gib = VISION_GPU_GIB if vision_gpu else 0.0
    trunk_gib = model.trunk_bytes / GIB if model.trunk_bytes else 0.0
    budget = vram_total - reserves_gib - work_gib - mtp_gib - vgpu_gib
    model_ctx = int(model.context_length or 262144)
    # context: the total cells; with several request slots each request gets context / slots
    if settings.context:
        ctx = int(settings.context)
        auto = False
        if ctx > model_ctx:
            warnings.append(f"{ctx:,} tokens is more than the model was trained for ({model_ctx:,}): answers past that can lose the thread")
    else:
        auto = True
        options = [c * slots for c in CONTEXTS if c <= model_ctx] or [8192 * slots]
        ctx = options[0]
        for c in options:
            if trunk_gib + kv_gib(c, settings.kv) <= budget:
                ctx = c
        if slots > 1:
            notes.append(f"{slots} request slots share {ctx:,} tokens of context: {ctx // slots:,} per request")
    need = trunk_gib + kv_gib(ctx, settings.kv) + reserves_gib + work_gib + mtp_gib + vgpu_gib
    fits = need <= vram_total if vram_total else False
    if vram_total and not fits:
        warnings.append(f"the model and its context need about {need:.1f} GiB of video memory and the cards have {vram_total:.1f} GiB: "
                        "the engine keeps the rest of the experts in RAM, which is slower (choose a smaller context or KV format)")
    ram_need = (model.ple_bytes / GIB) + 4.0
    if machine.ram_gib and ram_need > machine.ram_gib - 4:
        warnings.append(f"about {ram_need:.0f} GiB of RAM is wanted (the PLE table stays in RAM) and the computer has {machine.ram_gib:.0f} GiB")
    # speed switches (each one measured where it says; RX 6000 not measured by Strata's maintainers)
    env, extra = {}, []
    split = len(cards) > 1
    rdna2 = any(str(c.arch).startswith("gfx103") for c in cards)
    pipeline = bool(settings.pipeline_windows and split and mtp != "off" and slots == 1)
    if split and settings.split_overlap and not pipeline:
        env["STRATA_SPLIT_OVERLAP"] = "1"            # 2x RX 7900 XTX: code decode 53 -> 70.1 tok/s (docs/MULTI_GPU.md)
    if rdna2 and settings.hc_persist:
        env["STRATA_HC_PERSIST"] = "1"               # 2x RX 6900 XT (gfx1030), layer split: -6.6 % / -4.4 % ms per verify window at 4K / 32K
                                                     # (docs/bench-results/2026-10-12-hc-persist-gfx1030); -4.2 % / -2.8 % beside other switches
    if pipeline:
        extra += ["--pipeline-windows", "2"]          # NVIDIA / Arc opt-in, default on RDNA4; RX 6000 not measured
    if slots > 1:
        env["STRATA_PIPED_CONCURRENT"] = "1"          # 2x V100, Qwen4: writers 29-47 tok/s while a long prompt is read, was 9-33 (docs/QWEN4_35B.md)
    # page-locked RAM for the expert arena (AMD on Linux; see PIN_MARGIN_GIB)
    arena_gib = (model.expert_bytes or 0) / GIB
    amd_linux = LINUX and bool(cards) and all(c.vendor == "amd" for c in cards)
    pin_limit = float(getattr(machine, "pin_limit_gib", 0.0) or 0.0) if amd_linux else 0.0
    if amd_linux and (settings.pin_gib > 0 or pin_limit > 0):
        cap = int(settings.pin_gib) if settings.pin_gib > 0 else max(PIN_MIN_GIB, int(pin_limit) - PIN_MARGIN_GIB)
        env["STRATA_ARENA_PIN_GIB"] = str(cap)
        env["STRATA_PIN_RESERVE_MIB"] = str(PIN_RESERVE_MIB)
    env.update(settings.env_pairs())
    pin_raw = str(env.get("STRATA_ARENA_PIN_GIB", "")).strip()
    pin_gib = int(pin_raw) if pin_raw.isdigit() and int(pin_raw) > 0 else None       # ("0": the whole arena, no cap)
    if pin_gib and arena_gib > pin_gib:
        notes.append(f"the experts' copy in RAM is {arena_gib:.1f} GiB and the graphics driver lets a program lock about {pin_limit:.0f} GiB: "
                     f"{pin_gib} GiB of it is locked for the cards, the rest is read through a staging buffer (a little slower)"
                     if pin_limit > 0 else
                     f"{pin_gib} GiB of the experts' {arena_gib:.1f} GiB copy in RAM is locked for the cards (your setting); "
                     "the rest is read through a staging buffer")
    if settings.extra_args.strip():
        import shlex  # noqa: PLC0415
        try:
            extra += shlex.split(settings.extra_args)
        except ValueError:
            warnings.append("the extra engine options could not be read (an unclosed quote?): they are left out")
    # sampling: the model's own, then the person's changes
    sampling = model.sampling()
    sampling.update(gguf_scan.clean_sampling(settings.sampling_overrides()))
    src_words = model.sampling_source()
    if settings.sampling_overrides():
        src_words += " + your settings"
    if not sampling:
        src_words = ("none in the file: the server uses the model card's (thinking: temperature 1.0, top-p 0.95, top-k 20; "
                     "no thinking: 0.7, 0.8, 20, presence penalty 1.5)")
    # disk: the trunk view is a copy of the trunk; the pack and the draft runtime are small
    disk = (model.trunk_bytes or 0) / 1e9 + 1.0 + (1.0 if mtp != "off" else 0.0)
    plan = Plan(model=model, cards=cards, context=int(ctx), context_auto=auto, kv=settings.kv, slots=slots, prefill=int(prefill), mtp=mtp,
                mtp_k=int(settings.mtp_k), mtp_source=src if mtp != "off" else None, vision=bool(mmproj), mmproj=mmproj,
                vision_device="gpu" if vision_gpu else "cpu", reserve_mib=int(reserve_first), reserve_later_mib=reserve_later, env=env, extra_args=extra,
                sampling=sampling, sampling_source=src_words, fits=fits, vram_total_gib=round(vram_total, 2), vram_need_gib=round(need, 2),
                pin_gib=pin_gib, pin_limit_gib=round(pin_limit, 2), arena_gib=round(arena_gib, 2),
                ram_need_gib=round(ram_need, 1), disk_need_gb=round(disk, 1), notes=notes, warnings=warnings, blockers=blockers)
    return plan


# ================================================================================================ the run config
def engine_args(plan: Plan, paths: Paths, machine=None) -> list[str]:
    """The engine's arguments: qwen4_family.gguf_engine_args (what Strata's own setup writes for the GGUF build), with this plan's prompt chunk,
    reserve and switches."""
    ple = plan.model.ple_file
    args = QF.gguf_engine_args(paths.trunk, ple, pack=paths.pack, profile=paths.profile, vision=plan.mmproj, ctx=plan.context, kv=plan.kv,
                               vram_gb=min((c.vram_gib for c in plan.cards), default=None) or None,
                               ram_gb=getattr(machine, "ram_gib", None) or None, backend="hip" if any(c.vendor == "amd" for c in plan.cards) else "cuda")
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a == "--prefill" and i + 1 < len(args):
            out += [a, str(plan.prefill)]
            i += 2
            continue
        if a == "--vram-reserve-mib" and i + 1 < len(args):
            out += [a, str(plan.reserve_mib)]
            i += 2
            continue
        out.append(a)
        i += 1
    if plan.reserve_later_mib is not None and len(plan.cards) > 1:
        out += ["--vram-reserve-later-mib", str(plan.reserve_later_mib)]
    out += plan.extra_args
    return out


def run_config(plan: Plan, paths: Paths, settings: Settings, *, engine_ref: str, lib_dirs: list, vision_exe: Path | None, log: Path,
               machine=None, vision_threads: int | None = None) -> dict:
    """The run config serve/server.py starts from (the same keys Strata's setup writes for the GGUF build)."""
    alias = _alias(plan.model, settings)
    effort = settings.effort
    cfg = {
        "exe": engine_ref,
        "args": engine_args(plan, paths, machine),
        "cwd": str(TERMINAL),
        "tokenizer": str(paths.tokenizer),
        "model_name": alias,
        "arch": QF.ARCH,
        "qwen4_build": GGUF_BUILD,
        "log": str(log),
        "lib_dirs": [str(d) for d in lib_dirs],
        "port": int(settings.port),
        "host": settings.host,
        "drafting": "off",
        QF.EFFORT_CONFIG_KEY: effort,
        "thinking": "off" if effort == "off" else "on",
        "open_browser": False,
        "api_monitor": bool(settings.live_tokens),
        "api_monitor_local": True,
        "zipwinner": {"model": plan.model.key, "files": [str(p) for p in plan.model.files]},
        # LM Studio's routes (/api/v0/*, /v1/completions) and the model facts its model list shows (serve/server_parts/lmstudio.py)
        "lmstudio_api": lmstudio_facts(plan.model),
    }
    if any(c.vendor == "amd" for c in plan.cards):
        cfg["backend"] = "hip"
    if len(plan.cards) > 1:
        cfg["gpu"] = [c.index for c in plan.cards]
        cfg["layer_split"] = settings.layer_split or "auto"
        cfg["gpus_asked"] = True
    elif plan.cards:
        cfg["gpu"] = plan.cards[0].index
        cfg["gpus_asked"] = True
    if plan.env:
        cfg["env"] = dict(plan.env)
    if plan.slots > 1:
        cfg["parallel"] = int(plan.slots)
    if plan.mtp != "off" and (paths.mtp_rt / "dense.bin").is_file():
        cfg[QF.MTP_CONFIG_KEY] = str(paths.mtp_rt)
        cfg[QF.MTP_MODE_KEY] = "on" if plan.mtp == "on" else "auto"
        cfg[QF.MTP_SPEC_CONFIG_KEY] = int(plan.mtp_k)
    if plan.mmproj is not None and vision_exe is not None:
        gpu = plan.vision_device == "gpu"
        default_tokens = 1024 if gpu else 300
        cfg["vision"] = {"exe": str(vision_exe), "mmproj": str(plan.mmproj), "model": str(paths.trunk), "gpu": gpu,
                         "max_tokens": int(settings.vision_tokens or default_tokens)}
        if not gpu:
            cfg["vision"]["threads"] = int(vision_threads or 1)
    if plan.sampling:
        cfg["sampling"] = dict(plan.sampling)
    if settings.require_api_key:
        cfg["api_key"] = settings.api_key or new_key()
    else:
        cfg["api_key"] = "none"
    return cfg


def lmstudio_facts(model: gguf_scan.Model) -> dict:
    facts = {"arch": model.head.arch, "quantization": model.quant if model.quant and model.quant != "?" else None,
             "max_context_length": int(model.context_length) if model.context_length else None, "format": "gguf"}
    return {k: v for k, v in facts.items() if v}


def new_key() -> str:
    return "zw-" + secrets.token_urlsafe(24)


def describe(plan: Plan) -> list[str]:
    """The plan in plain lines, for the Settings screen and the log."""
    lines = []
    cards = ", ".join(f"GPU {c.index} {c.name} ({c.vram_gib:.0f} GB{', desktop' if c.display else ''})" for c in plan.cards) or "none"
    lines.append(f"Cards: {cards}" + (" - layer split, each card holds its own layers" if len(plan.cards) > 1 else ""))
    lines.append(f"Context: {plan.context:,} tokens ({plan.kv} K/V)" + ((" - chosen to keep every weight on the cards" if plan.fits else " - the smallest, as the weights do not all fit on the cards")
                    if plan.context_auto else "")
                 + (f", {plan.per_request_context:,} per request" if plan.slots > 1 else ""))
    lines.append(f"Requests at once: {plan.slots}" + (" (fastest single answer)" if plan.slots == 1 else " (more total tokens per second, each answer slower)"))
    lines.append(f"Draft layer (MTP): {plan.mtp}" + (f", {plan.mtp_k} tokens per step, from {MTP_SOURCE_WORDS.get(plan.mtp_source, plan.mtp_source)}"
                                                     if plan.mtp != "off" else ""))
    lines.append(f"Pictures: {'on (' + plan.mmproj.name + ', ' + plan.vision_device.upper() + ')' if plan.vision and plan.mmproj else 'off'}")
    lines.append(f"Prompt chunk: {plan.prefill:,} tokens; video memory kept free: {plan.reserve_mib} MiB" +
                 (f" (later cards {plan.reserve_later_mib} MiB)" if plan.reserve_later_mib is not None else ""))
    lines.append(f"Video memory: about {plan.vram_need_gib:.1f} of {plan.vram_total_gib:.1f} GiB (estimate)" + ("" if plan.fits else " - does not all fit"))
    if plan.pin_gib:
        lines.append(f"Locked RAM for the experts: at most {plan.pin_gib} GiB" +
                     (f" of their {plan.arena_gib:.1f} GiB" if plan.arena_gib else "") +
                     (f"; the graphics driver allows about {plan.pin_limit_gib:.1f} GiB" if plan.pin_limit_gib else ""))
    memory = {"STRATA_ARENA_PIN_GIB", "STRATA_PIN_RESERVE_MIB"}
    switches = {k: v for k, v in plan.env.items() if k not in memory}
    if switches:
        lines.append("Speed switches: " + " ".join(f"{k}={v}" for k, v in switches.items()))
    if plan.sampling:
        lines.append(f"Sampling: {', '.join(f'{k} {v}' for k, v in plan.sampling.items())} - from {plan.sampling_source}")
    else:
        lines.append(f"Sampling: {plan.sampling_source}")
    return lines

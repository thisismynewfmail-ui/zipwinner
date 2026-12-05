"""What this computer has: graphics cards (AMD through the kernel driver's files, NVIDIA through nvidia-smi), the CPU, RAM, the
system, and the things that stop an AMD card from being used (no /dev/kfd access, no ROCm runtime).

Nothing here loads a GPU library: the AMD cards are read from /sys (the numbering HIP_VISIBLE_DEVICES uses), live readings come
from the same files (serve/telemetry.py), and every function returns what it could read instead of raising.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parent
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

GIB = 1 << 30

# AMD PCI device ids (and the revision that tells cards of one chip apart) -> the name on the box
AMD_NAMES = {
    (0x73BF, 0xC3): "Radeon RX 6800", (0x73BF, 0xC1): "Radeon RX 6800 XT", (0x73BF, 0xC0): "Radeon RX 6900 XT",
    (0x73BF, 0xCF): "Radeon RX 6800", (0x73A5, None): "Radeon RX 6950 XT", (0x73AF, None): "Radeon RX 6900 XT",
    (0x73DF, 0xC1): "Radeon RX 6700 XT", (0x73DF, 0xC5): "Radeon RX 6700 XT", (0x73DF, 0xFF): "Radeon RX 6700",
    (0x73FF, None): "Radeon RX 6600 / 6600 XT", (0x73EF, None): "Radeon RX 6650 XT", (0x744C, 0xC8): "Radeon RX 7900 XTX",
    (0x744C, 0xCC): "Radeon RX 7900 XT", (0x7480, None): "Radeon RX 7600 / 7700", (0x7550, None): "Radeon RX 9070 / 9070 XT",
}
#: the architectures the release's RX 6000 engine package is built for (strata-q4-lite ... -hip-rx6000)
RX6000_ARCHS = ("gfx1030", "gfx1031", "gfx1032")


@dataclass
class Card:
    index: int                   # as the GPU runtime numbers it (HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES)
    vendor: str                  # amd | nvidia
    name: str
    arch: str = ""               # gfx1030, or NVIDIA's compute capability "8.6"
    vram_gib: float = 0.0
    pci: str | None = None       # 0000:0b:00.0
    pcie: str | None = None      # "PCIe 4.0 x16"
    display: bool | None = None  # a monitor is connected to it (the desktop uses some of its memory)
    device_dir: str | None = None
    gtt_gib: float = 0.0         # AMD: the driver's GTT pool (mem_info_gtt_total), the system memory the card may map; 0 = not read

    @property
    def short(self) -> str:
        return f"GPU {self.index}: {self.name} {self.vram_gib:.0f} GB"


@dataclass
class Machine:
    os_name: str = ""
    desktop: str = ""
    kernel: str = ""
    cpu_name: str = ""
    cpu_cores: int = 0           # physical
    cpu_threads: int = 0
    ram_gib: float = 0.0
    ram_free_gib: float = 0.0
    cards: list = field(default_factory=list)
    rocm: str | None = None
    kfd_access: bool | None = None
    ttm_limit_gib: float = 0.0   # Linux: the kernel's TTM page limit (/sys/module/ttm/parameters/pages_limit); 0 = not read
    problems: list = field(default_factory=list)       # plain sentences: what stops the cards from being used
    notes: list = field(default_factory=list)

    @property
    def amd(self) -> list:
        return [c for c in self.cards if c.vendor == "amd"]

    @property
    def nvidia(self) -> list:
        return [c for c in self.cards if c.vendor == "nvidia"]

    @property
    def backend(self) -> str:
        """The engine backend of the cards that run the model: hip when there are AMD cards, else cuda (NVIDIA), else none."""
        return "hip" if self.amd else "cuda" if self.nvidia else "none"

    @property
    def total_vram_gib(self) -> float:
        cards = self.amd or self.nvidia
        return sum(c.vram_gib for c in cards)

    @property
    def pin_limit_gib(self) -> float:
        """AMD on Linux: the page-locked RAM the amdgpu driver lets the engine register for the cards, the smaller of the kernel's TTM page
        limit and the smallest GTT pool (both about half the RAM unless the kernel was told otherwise); half the RAM when neither could
        be read.  0.0 without AMD cards: NVIDIA's Linux driver has no such ceiling (engine/include/strata/core/pin_budget.hpp)."""
        if not self.amd:
            return 0.0
        known = [v for v in [self.ttm_limit_gib] + [c.gtt_gib for c in self.amd] if v and v > 0]
        if known:
            return min(known)
        return self.ram_gib / 2 if self.ram_gib else 0.0

    def summary(self) -> str:
        cards = ", ".join(c.short for c in self.cards) or "no supported graphics card found"
        return (f"{self.cpu_name or 'CPU'} ({self.cpu_cores} cores / {self.cpu_threads} threads), {self.ram_gib:.0f} GB RAM, "
                f"{cards}; {self.os_name or platform.system()}")


# --------------------------------------------------------------------------------------------- small readers
def _read(path, default: str = "") -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def _props(path) -> dict:
    out = {}
    for line in _read(path).splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = parts[1].strip()
    return out


def os_release(path: str = "/etc/os-release") -> str:
    p = {}
    for line in _read(path).splitlines():
        k, _, v = line.partition("=")
        p[k.strip()] = v.strip().strip('"')
    return p.get("PRETTY_NAME") or p.get("NAME") or platform.platform()


def desktop_name(env=None) -> str:
    env = os.environ if env is None else env
    return str(env.get("XDG_CURRENT_DESKTOP") or env.get("DESKTOP_SESSION") or "").strip()


def cpu_info(cpuinfo: str = "/proc/cpuinfo") -> tuple[str, int, int]:
    """(model name, physical cores, logical threads)."""
    text = _read(cpuinfo)
    name, cores, threads, phys = "", set(), 0, None
    for line in text.splitlines():
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k == "processor":
            threads += 1
        elif k == "model name" and not name:
            name = " ".join(v.split())
        elif k == "physical id":
            phys = v
        elif k == "core id":
            cores.add((phys, v))
    threads = threads or (os.cpu_count() or 1)
    if not name:
        name = platform.processor() or "CPU"
    return name, len(cores) or max(1, threads // 2), threads


def mem_info(meminfo: str = "/proc/meminfo") -> tuple[float, float]:
    """(total GiB, available GiB)."""
    vals = {}
    for line in _read(meminfo).splitlines():
        k, _, v = line.partition(":")
        try:
            vals[k.strip()] = int(v.split()[0]) * 1024
        except (ValueError, IndexError):
            pass
    total = vals.get("MemTotal", 0)
    if not total:
        try:
            import psutil  # noqa: PLC0415
            vm = psutil.virtual_memory()
            return vm.total / GIB, vm.available / GIB
        except Exception:                                      # noqa: BLE001
            return 0.0, 0.0
    return total / GIB, vals.get("MemAvailable", vals.get("MemFree", 0)) / GIB


def ttm_limit_gib(sysfs: str | None = None) -> float:
    """The kernel's TTM page limit in GiB: the most system memory the GPU drivers that use TTM (amdgpu) may hold for the cards,
    page-locked memory included.  The kernel sets it to half the RAM unless the ttm.pages_limit option says otherwise.  0.0 when it
    cannot be read."""
    text = _read(Path(sysfs or "/sys") / "module" / "ttm" / "parameters" / "pages_limit")
    if not text.isdigit():
        return 0.0
    try:
        page = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        page = 4096
    return int(text) * page / GIB


def rocm_version() -> str | None:
    for p in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
        v = _read(p)
        if v:
            return v.split("-")[0]
    for d in sorted(Path("/opt").glob("rocm-*"), reverse=True) if Path("/opt").is_dir() else []:
        v = _read(d / ".info" / "version")
        if v:
            return v.split("-")[0]
    return None


# --------------------------------------------------------------------------------------------- AMD
def amd_name(device_dir: str | None) -> str:
    if not device_dir:
        return "AMD Radeon"
    product = _read(Path(device_dir) / "product_name")
    if product:
        return product
    try:
        dev = int(_read(Path(device_dir) / "device"), 16)
        rev = int(_read(Path(device_dir) / "revision") or "0", 16)
    except ValueError:
        return "AMD Radeon"
    return AMD_NAMES.get((dev, rev)) or AMD_NAMES.get((dev, None)) or f"AMD Radeon (device {dev:04x})"


def _pcie(device_dir: str | None) -> str | None:
    if not device_dir:
        return None
    speed = _read(Path(device_dir) / "current_link_speed")
    width = _read(Path(device_dir) / "current_link_width")
    gen = {"2.5": "1.0", "5.0": "2.0", "8.0": "3.0", "16.0": "4.0", "32.0": "5.0", "64.0": "6.0"}.get(speed.split(" ")[0] if speed else "", None)
    if not gen and not width:
        return None
    return f"PCIe {gen or '?'} x{width or '?'}"


_BDF = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


def _displays(drm_root: str = "/sys/class/drm") -> set:
    """The PCI addresses of the cards a monitor is connected to (a connector cardN-<port> whose status is "connected")."""
    out = set()
    try:
        entries = list(Path(drm_root).iterdir())
    except OSError:
        return out
    for e in entries:
        if not re.match(r"card\d+-", e.name) or _read(e / "status") != "connected":
            continue
        try:
            real = Path(os.path.realpath(e))            # .../0000:0b:00.0/drm/card0/card0-DP-1
        except OSError:
            continue
        for parent in real.parents:
            if _BDF.match(parent.name):
                out.add(parent.name)
                break
    return out


def amd_cards(kfd_root: str | None = None, sysfs: str | None = None) -> list[Card]:
    """The AMD cards of the kernel driver's topology, numbered as HIP numbers them."""
    try:
        from strata_control import engine_component  # noqa: PLC0415
        from serve import telemetry  # noqa: PLC0415
    except Exception:                                          # noqa: BLE001
        return []
    found = engine_component.hip_cards_present(kfd_root)
    shown = _displays(os.path.join(sysfs or "/sys", "class", "drm"))
    cards = []
    for c in found:
        dev = telemetry.amd_device_dir(c["index"], sysfs)
        pci = Path(os.path.realpath(dev)).name if dev else None
        vram = c.get("vram_gb") or 0.0
        gtt = 0.0
        if dev:
            total = _read(Path(dev) / "mem_info_vram_total")
            if total.isdigit():
                vram = int(total) / GIB
            total = _read(Path(dev) / "mem_info_gtt_total")
            if total.isdigit():
                gtt = int(total) / GIB
        cards.append(Card(index=c["index"], vendor="amd", name=amd_name(dev), arch=c.get("arch", ""), vram_gib=round(vram, 2), pci=pci,
                          pcie=_pcie(dev), display=(pci in shown) if pci else None, device_dir=dev, gtt_gib=round(gtt, 2)))
    return cards


def nvidia_cards() -> list[Card]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=index,name,memory.total,pci.bus_id,compute_cap,display_active", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        try:
            vram = float(parts[2]) / 1024
        except ValueError:
            vram = 0.0
        cards.append(Card(index=int(parts[0]), vendor="nvidia", name=parts[1], arch=parts[4] if len(parts) > 4 else "", vram_gib=round(vram, 2),
                          pci=parts[3].lower(), display=(parts[5].lower() == "enabled") if len(parts) > 5 else None))
    return cards


def kfd_problem(dev: str = "/dev/kfd") -> str | None:
    """The plain sentence when this user cannot open the AMD compute device, else None."""
    if not os.path.exists(dev):
        return ("/dev/kfd is missing: the amdgpu kernel driver with compute support is not loaded "
                "(install the amdgpu driver or a kernel that has it, then restart)")
    if not os.access(dev, os.R_OK | os.W_OK):
        return ("this user cannot open /dev/kfd: add yourself to the render and video groups "
                "(sudo usermod -aG render,video $USER), then log out and back in")
    return None


def detect(*, kfd_root: str | None = None, sysfs: str | None = None, with_nvidia: bool = True) -> Machine:
    m = Machine()
    m.os_name = os_release() if sys.platform.startswith("linux") else platform.platform()
    m.desktop = desktop_name()
    m.kernel = platform.release()
    m.cpu_name, m.cpu_cores, m.cpu_threads = cpu_info()
    m.ram_gib, m.ram_free_gib = mem_info()
    m.cards = amd_cards(kfd_root, sysfs)
    if with_nvidia and not m.cards:
        m.cards = nvidia_cards()
    if m.amd:
        m.rocm = rocm_version()
        m.ttm_limit_gib = round(ttm_limit_gib(sysfs), 2)
        problem = kfd_problem()
        m.kfd_access = problem is None
        if problem:
            m.problems.append(problem)
        other = sorted({c.arch for c in m.amd if c.arch not in RX6000_ARCHS})
        if other:
            m.notes.append("cards other than the RX 6000 series (" + ", ".join(other) + ") use Strata's package for their own architecture")
        if len({c.arch for c in m.amd}) > 1:
            m.notes.append("the AMD cards are of different architectures: a split needs one engine build that has code for all of them")
    elif not m.cards:
        m.problems.append("no AMD or NVIDIA graphics card was found: the engine needs one")
    if sys.platform.startswith("linux") and m.cards:
        for c in m.cards:
            if c.display:
                m.notes.append(f"GPU {c.index} drives a monitor: the desktop keeps some of its memory, so it gets a slightly larger reserve")
    return m


def live(cards: list, *, amd: bool = True) -> list[dict]:
    """Readings of the cards now: [{"index", "util", "mem_used", "mem_total", "temp", "power"}]; missing values are None."""
    out = []
    try:
        from serve import telemetry  # noqa: PLC0415
    except Exception:                                          # noqa: BLE001
        return out
    for c in cards:
        try:
            r = telemetry.gpu_reader(c.index, amd=amd and c.vendor == "amd")
            got = r.read() if r is not None and getattr(r, "ok", lambda: True)() else {}
        except Exception:                                      # noqa: BLE001
            got = {}
        out.append({"index": c.index, **{k: got.get(k) for k in ("util", "mem_used", "mem_total", "temp", "power")}})
    return out


def lan_addresses() -> list[str]:
    """This computer's IPv4 addresses on its networks (not 127.x), best first: the one the default route leaves by."""
    import socket  # noqa: PLC0415
    found: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))               # no packet is sent: this only picks the outgoing interface
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                found.append(ip)
        finally:
            s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in found and not ip.startswith("127."):
                found.append(ip)
    except OSError:
        pass
    return found

"""zipwinner/hardware.py on a fake /sys of two RX 6800 cards (no GPU, no driver)."""
from __future__ import annotations

import os
from pathlib import Path

from zipwinner import hardware as H


def _w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def fake_sys(root: Path, cards=(("0000:0b:00.0", 128, "0x73bf", "0xc3", True), ("0000:0e:00.0", 129, "0x73bf", "0xc3", False))) -> Path:
    sys_ = root / "sys"
    nodes = sys_ / "class" / "kfd" / "kfd" / "topology" / "nodes"
    _w(nodes / "0" / "properties", "cpu_cores_count 12\nsimd_count 0\ngfx_target_version 0\n")
    for i, (bdf, minor, dev, rev, shown) in enumerate(cards, start=1):
        _w(nodes / str(i) / "properties", f"cpu_cores_count 0\nsimd_count 120\ngfx_target_version 100300\ndrm_render_minor {minor}\n")
        _w(nodes / str(i) / "mem_banks" / "0" / "properties", "heap_type 1\nsize_in_bytes 17163091968\n")
        pci = sys_ / "devices" / "pci0000:00" / "0000:00:01.1" / bdf
        for name, value in (("device", dev), ("revision", rev), ("mem_info_vram_total", "17163091968"), ("mem_info_vram_used", "1073741824"),
                            ("mem_info_gtt_total", "33715493888"),
                            ("current_link_speed", "16.0 GT/s PCIe"), ("current_link_width", "16"), ("gpu_busy_percent", "7")):
            _w(pci / name, value + "\n")
        render = pci / "drm" / f"renderD{minor}"
        render.mkdir(parents=True)
        os.symlink(pci, render / "device")
        drm = sys_ / "class" / "drm"
        drm.mkdir(parents=True, exist_ok=True)
        os.symlink(render, drm / f"renderD{minor}")
        conn = pci / "drm" / f"card{i - 1}" / f"card{i - 1}-DP-1"
        _w(conn / "status", "connected\n" if shown else "disconnected\n")
        os.symlink(conn, drm / f"card{i - 1}-DP-1")
    return sys_


def test_two_rx6800_are_found_named_and_numbered(tmp_path):
    sys_ = fake_sys(tmp_path)
    cards = H.amd_cards(str(sys_ / "class" / "kfd" / "kfd" / "topology" / "nodes"), str(sys_))
    assert [c.index for c in cards] == [0, 1]
    assert all(c.name == "Radeon RX 6800" and c.arch == "gfx1030" for c in cards)
    assert cards[0].vram_gib == 15.98 and cards[0].pcie == "PCIe 4.0 x16"
    assert cards[0].pci == "0000:0b:00.0" and cards[0].display is True and cards[1].display is False
    assert cards[0].gtt_gib == 31.4 and cards[1].gtt_gib == 31.4                # amdgpu's GTT pool: half of 62.8 GiB


def test_the_drivers_page_locked_limit(tmp_path):
    """What amdgpu lets the engine lock for the cards: the smaller of the kernel's TTM page limit and the GTT pools, half the RAM
    when neither is readable; nothing for NVIDIA."""
    sys_ = fake_sys(tmp_path)
    assert H.ttm_limit_gib(str(sys_)) == 0.0                                   # not there: unknown
    _w(sys_ / "module" / "ttm" / "parameters" / "pages_limit", "8231321\n")    # 31.4 GiB of 4 KiB pages
    assert round(H.ttm_limit_gib(str(sys_)), 1) == 31.4
    m = H.Machine(ram_gib=62.8, ttm_limit_gib=47.1)
    m.cards = [H.Card(0, "amd", "Radeon RX 6800", "gfx1030", 15.98, gtt_gib=31.4), H.Card(1, "amd", "Radeon RX 6800", "gfx1030", 15.98, gtt_gib=31.4)]
    assert m.pin_limit_gib == 31.4
    m.ttm_limit_gib = 20.0
    assert m.pin_limit_gib == 20.0
    m.ttm_limit_gib = 0.0
    for c in m.cards:
        c.gtt_gib = 0.0
    assert m.pin_limit_gib == 31.4                                             # half the RAM
    m.cards = [H.Card(0, "nvidia", "RTX 3090", "8.6", 24.0)]
    assert m.pin_limit_gib == 0.0


def test_cpu_and_memory_files(tmp_path):
    cpu = tmp_path / "cpuinfo"
    blocks = []
    for t in range(12):
        blocks.append(f"processor\t: {t}\nmodel name\t: AMD Ryzen 5 3600 6-Core Processor\nphysical id\t: 0\ncore id\t\t: {t % 6}\n")
    cpu.write_text("\n".join(blocks))
    assert H.cpu_info(str(cpu)) == ("AMD Ryzen 5 3600 6-Core Processor", 6, 12)
    mem = tmp_path / "meminfo"
    mem.write_text("MemTotal:       65777016 kB\nMemFree:  1000 kB\nMemAvailable:   60000000 kB\n")
    total, free = H.mem_info(str(mem))
    assert round(total) == 63 and round(free) == 57


def test_names_by_device_id_and_revision(tmp_path):
    d = tmp_path / "dev"
    _w(d / "device", "0x73bf")
    _w(d / "revision", "0xc1")
    assert H.amd_name(str(d)) == "Radeon RX 6800 XT"
    _w(d / "product_name", "AMD Radeon RX 6800")
    assert H.amd_name(str(d)) == "AMD Radeon RX 6800"
    assert H.amd_name(None) == "AMD Radeon"


def test_kfd_problem(tmp_path):
    assert "missing" in H.kfd_problem(str(tmp_path / "kfd"))
    f = tmp_path / "kfd2"
    f.write_text("")
    assert H.kfd_problem(str(f)) is None

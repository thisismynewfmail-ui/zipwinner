"""install.sh (the repository root's ZipWinner installer), run offline: Strata's Terminal is faked by a python3 that is this test's
own interpreter, and the source archive is a file:// archive made from this checkout. Nothing is downloaded."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]                 # the repository
INSTALL = ROOT / "install.sh"

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("sh") or not shutil.which("tar"), reason="install.sh is for Linux")


def _has_packages() -> bool:
    try:
        import jinja2, numpy, regex, textual  # noqa: F401, E401, PLC0415
        return True
    except ImportError:
        return False


needs_packages = pytest.mark.skipif(not _has_packages(), reason="this Python lacks textual, numpy, regex or jinja2 (ZipWinner's packages)")


def fake_strata(tmp_path: Path) -> Path:
    """A Strata data folder whose bundled python3 is this test's interpreter (a wrapper, so a virtual environment stays active)."""
    d = tmp_path / "strata"
    py = d / "terminal" / "current" / "python" / "bin" / "python3"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    return d


def run_install(tmp_path: Path, **env) -> subprocess.CompletedProcess:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    e = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(tmp_path), "STRATA_DATA_DIR": str(fake_strata(tmp_path)),
         "ZIPWINNER_DESKTOP": "0", **env}
    return subprocess.run(["sh", str(INSTALL)], cwd=str(ROOT), env=e, capture_output=True, text=True, timeout=300)


@needs_packages
def test_install_from_this_checkout(tmp_path):
    out = run_install(tmp_path, ZIPWINNER_FROM="checkout")
    assert out.returncode == 0, out.stdout + out.stderr
    home = tmp_path / "home"
    assert "Strata's Terminal: already installed" in out.stdout and "ZipWinner 1.0.0: ok" in out.stdout
    launcher = home / ".local" / "bin" / "zipwinner"
    assert os.access(launcher, os.X_OK)
    text = launcher.read_text()
    assert f'APP="{ROOT}/terminal"' in text and str(home / "ZipWinner" / "models") in text
    assert (home / "ZipWinner" / "models" / "README.txt").is_file()
    run = subprocess.run([str(launcher), "models"], env={"PATH": "/usr/bin:/bin", "HOME": str(home)}, capture_output=True, text=True,
                         timeout=60, cwd=str(tmp_path))
    assert run.returncode == 0 and f"Models folder: {home / 'ZipWinner' / 'models'}" in run.stdout, run.stdout + run.stderr


@needs_packages
@pytest.mark.skipif(not shutil.which("curl"), reason="the file:// archive is read with curl")
def test_install_from_an_archive_with_its_checksum(tmp_path):
    archive = tmp_path / "zipwinner-main.tar.gz"
    subprocess.run(["tar", "-czf", str(archive), "--exclude=__pycache__", "--exclude=terminal/tests", "--exclude=terminal/crates",
                    "--transform", "s,^,zipwinner-main/,", "terminal", "engine/third_party/strata-gguf-py", "LICENSE", "notices"],
                   cwd=str(ROOT), check=True, timeout=120)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    bad = run_install(tmp_path, ZIPWINNER_FROM="download", ZIPWINNER_ARCHIVE_URL=archive.as_uri(), ZIPWINNER_SHA256="0" * 64)
    assert bad.returncode != 0 and "does not have the SHA-256" in bad.stderr
    data = tmp_path / "data"
    out = run_install(tmp_path, ZIPWINNER_FROM="download", ZIPWINNER_ARCHIVE_URL=archive.as_uri(), ZIPWINNER_SHA256=digest,
                      XDG_DATA_HOME=str(data))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Checksum ok." in out.stdout
    app = data / "zipwinner" / "app"
    assert (app / "1.0.0" / "terminal" / "zipwinner" / "__main__.py").is_file()
    assert (app / "1.0.0" / "engine" / "third_party" / "strata-gguf-py").is_dir() and (app / "1.0.0" / "LICENSE").is_file()
    assert os.path.realpath(app / "current") == str((app / "1.0.0").resolve())
    assert not list(app.glob("*.incoming"))
    launcher = tmp_path / "home" / ".local" / "bin" / "zipwinner"
    assert f'APP="{app / "current"}/terminal"' in launcher.read_text()
    again = run_install(tmp_path, ZIPWINNER_FROM="download", ZIPWINNER_ARCHIVE_URL=archive.as_uri(), XDG_DATA_HOME=str(data))
    assert again.returncode == 0 and "SHA-256 " + digest in again.stdout          # a second install replaces the first in place


def test_the_readme_line_is_the_installers_own():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    line = next(x.strip("# ").strip() for x in INSTALL.read_text(encoding="utf-8").splitlines() if "raw.githubusercontent.com" in x)
    assert line in readme and line.endswith("-o install.sh && sh install.sh")
    assert line in (ROOT / "docs" / "ZIPWINNER.md").read_text(encoding="utf-8")


def test_a_checkout_that_is_not_zipwinner_is_refused(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(INSTALL, other / "install.sh")
    home = tmp_path / "home"
    home.mkdir()
    out = subprocess.run(["sh", str(other / "install.sh")], cwd=str(other), capture_output=True, text=True, timeout=120,
                         env={"PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(tmp_path), "STRATA_DATA_DIR": str(fake_strata(tmp_path)),
                              "ZIPWINNER_FROM": "checkout", "ZIPWINNER_DESKTOP": "0"})
    if not _has_packages():
        assert out.returncode != 0                      # refused earlier: the fake Strata python lacks the packages
        return
    assert out.returncode != 0 and "is not a checkout of ZipWinner" in out.stderr

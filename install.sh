#!/bin/sh
# ZipWinner: one-line installer for Linux x86_64 (made for Linux Mint with two AMD Radeon RX 6800 cards; any Linux x86_64 with a
# graphics card Strata supports works the same way).
#
#     curl -fsSL --connect-timeout 15 --max-time 120 https://raw.githubusercontent.com/thisismynewfmail-ui/zipwinner/main/install.sh -o install.sh && sh install.sh
#
# Then run:  zipwinner
#
# What it does, in order (and nothing else; no administrator rights, nothing outside your home folder):
#   1. checks this computer: Linux x86_64, the graphics cards, and whether this user may use the AMD compute device (/dev/kfd);
#   2. installs Strata's Terminal with Strata's own installer, which checks its download against Strata's signed release feed, unless
#      it is already installed. ZipWinner runs on the Python and the packages that come with it, and the engine for your cards
#      comes later from the same signed feed (the first time you start a model);
#   3. downloads ZipWinner (this repository at ZIPWINNER_REF, default main) and unpacks the parts it runs into
#      ~/.local/share/zipwinner/app/<version>;
#   4. makes the models folder (~/ZipWinner/models), the `zipwinner` command in ~/.local/bin, and a menu entry;
#   5. checks that ZipWinner starts (`zipwinner --version`).
#
# Run in a checkout of this repository (`sh install.sh` beside the terminal/ folder), step 3 uses that checkout instead of a download.
#
# Settings (all optional):
#   ZIPWINNER_REF      branch, tag or commit to install (default main)
#   ZIPWINNER_REPO     owner/name on GitHub (default thisismynewfmail-ui/zipwinner)
#   ZIPWINNER_SHA256   the SHA-256 the downloaded archive must have (checked when set)
#   ZIPWINNER_ARCHIVE_URL  another address for the source archive (a mirror, or a test's file:// archive)
#   ZIPWINNER_FROM     download | checkout (default: checkout when run in one, else download)
#   ZIPWINNER_MODELS   the models folder (default ~/ZipWinner/models)
#   ZIPWINNER_HOME     where ZipWinner is unpacked (default ${XDG_DATA_HOME:-~/.local/share}/zipwinner)
#   ZIPWINNER_STRATA   update: run Strata's installer again even when its Terminal is there
#   ZIPWINNER_DESKTOP  0: no menu entry
#   STRATA_DATA_DIR, STRATA_BIN_DIR, STRATA_FEED: passed to Strata's installer (see its own header)
set -eu

REPO="${ZIPWINNER_REPO:-thisismynewfmail-ui/zipwinner}"
REF="${ZIPWINNER_REF:-main}"
ZW_HOME="${ZIPWINNER_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/zipwinner}"
MODELS="${ZIPWINNER_MODELS:-$HOME/ZipWinner/models}"
STRATA_DIR="${STRATA_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/strata}"
BIN_DIR="${STRATA_BIN_DIR:-$HOME/.local/bin}"
STRATA_INSTALLER="https://github.com/Niko1221/Strata/releases/latest/download/install.sh"

say() { printf '%s\n' "$*"; }
die() { printf 'zipwinner installer: %s\n' "$*" >&2; exit 1; }

# Everything below is one function, called on the last line: a download that stops half-way is a syntax error (nothing runs).
main() {
  # ---- tools
  if command -v curl >/dev/null 2>&1; then
    fetch() { curl -fsSL --connect-timeout 15 --speed-limit 1 --speed-time 60 --retry 1 --retry-delay 2 -o "$2" "$1"; }
  elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -q --dns-timeout=15 --connect-timeout=15 --read-timeout=60 --tries=2 --waitretry=2 -O "$2" "$1"; }
  else
    die "neither curl nor wget is installed, so nothing can be downloaded. Install one (sudo apt install curl) and run this again."
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    sha() { sha256sum "$1" | cut -d' ' -f1; }
  else
    sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
  fi
  command -v tar >/dev/null 2>&1 || die "tar is not installed; install it (sudo apt install tar) and run this again."

  # ---- 1. this computer
  os=$(uname -s); arch=$(uname -m)
  case "$os-$arch" in
    Linux-x86_64|Linux-amd64) ;;
    *) die "ZipWinner installs on Linux x86_64; this computer is $os $arch." ;;
  esac
  say "ZipWinner installer"
  cards=""
  if command -v lspci >/dev/null 2>&1; then
    cards=$(lspci 2>/dev/null | grep -iE '^[^ ]+ (vga compatible controller|3d controller|display controller)[^:]*:' \
            | sed 's/^[^ ]* [^:]*: *//; s/ *(rev [0-9a-fA-F]*)//' | grep -E 'AMD|ATI|NVIDIA' \
            | sed 's/^.*\[\(.*\)\]$/\1/' | awk 'NF { c[$0]++; if (!($0 in o)) { o[$0] = ++n; k[n] = $0 } } END { for (i = 1; i <= n; i++) printf "%s%s%s", (i > 1 ? ", " : ""), (c[k[i]] > 1 ? c[k[i]] " x " : ""), k[i] }' || true)
  fi
  say "  This computer: Linux x86_64${cards:+, graphics: $cards}"
  if [ -e /dev/kfd ]; then
    if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
      say "  Note: this user cannot use the AMD compute device (/dev/kfd) yet. Run this once, then log out and back in:"
      say "        sudo usermod -aG render,video \$USER"
    fi
  else
    case "$cards" in
      *Radeon*|*AMD*) say "  Note: /dev/kfd is missing: the amdgpu driver with compute support is not loaded. A current Linux Mint kernel has it; restart after a kernel update." ;;
    esac
  fi

  work=$(mktemp -d "${TMPDIR:-/tmp}/zipwinner-install.XXXXXX") || die "cannot make a temporary folder"
  trap 'rm -rf "$work"' EXIT INT TERM

  # ---- 2. Strata's Terminal (the Python ZipWinner runs on, and the signed engine feed)
  py="$STRATA_DIR/terminal/current/python/bin/python3"
  if [ -x "$py" ] && [ "${ZIPWINNER_STRATA:-}" != update ]; then
    say "  Strata's Terminal: already installed ($STRATA_DIR/terminal/current)"
  else
    say "Installing Strata's Terminal (its own installer, checked against its signed feed) ..."
    fetch "$STRATA_INSTALLER" "$work/strata-install.sh" || die "github.com did not answer, so Strata's installer could not be fetched. Check the internet connection and run this again; nothing was installed."
    if ! sh "$work/strata-install.sh"; then
      py=""
    fi
  fi
  if [ -z "$py" ] || [ ! -x "$py" ]; then
    if command -v python3 >/dev/null 2>&1 && python3 -c 'import textual, numpy, regex, jinja2' >/dev/null 2>&1; then
      py=$(command -v python3)
      say "  Strata's Terminal is not installed; ZipWinner will run on $py (it has the packages ZipWinner needs)."
    else
      die "Strata's Terminal could not be installed (the reason is printed above), and this computer's python3 lacks the packages ZipWinner needs (textual, numpy, regex, jinja2). Run this again when github.com answers."
    fi
  fi
  "$py" -c 'import textual, numpy, regex, jinja2' >/dev/null 2>&1 || die "$py lacks a package ZipWinner needs (textual, numpy, regex, jinja2). Run this again with ZIPWINNER_STRATA=update."

  # ---- 3. ZipWinner itself
  here=$(cd "$(dirname "$0")" 2>/dev/null && pwd || echo "")
  from="${ZIPWINNER_FROM:-}"
  if [ -z "$from" ]; then
    if [ -n "$here" ] && [ -f "$here/terminal/zipwinner/__main__.py" ]; then from=checkout; else from=download; fi
  fi
  if [ "$from" = checkout ]; then
    [ -n "$here" ] && [ -f "$here/terminal/zipwinner/__main__.py" ] || die "ZIPWINNER_FROM=checkout, but $here is not a checkout of ZipWinner (no terminal/zipwinner)."
    app="$here"
    say "  ZipWinner: this checkout ($app)"
  else
    url="${ZIPWINNER_ARCHIVE_URL:-https://codeload.github.com/$REPO/tar.gz/$REF}"
    say "Downloading ZipWinner ($REPO at $REF) ..."
    fetch "$url" "$work/zipwinner.tar.gz" || die "the download of $url failed (is ZIPWINNER_REF=$REF a branch, tag or commit of $REPO?). Nothing was installed."
    got=$(sha "$work/zipwinner.tar.gz")
    if [ -n "${ZIPWINNER_SHA256:-}" ]; then
      [ "$got" = "$ZIPWINNER_SHA256" ] || die "the download does not have the SHA-256 you gave (got $got). Nothing was installed."
      say "  Checksum ok."
    else
      say "  SHA-256 $got (set ZIPWINNER_SHA256 to have it checked)"
    fi
    mkdir -p "$work/src"
    # only what ZipWinner runs: terminal/ and the vendored GGUF library, with the licences
    name=$(tar -tzf "$work/zipwinner.tar.gz" 2>/dev/null | sed -n 's#^\([^/]*\)/.*#\1#p' | head -1)
    [ -n "$name" ] || die "the download is not a source archive. Nothing was installed."
    tar -xzf "$work/zipwinner.tar.gz" -C "$work/src" "$name/terminal" "$name/engine/third_party/strata-gguf-py" "$name/LICENSE" "$name/notices" \
      || die "the archive could not be unpacked (is the disk full, or is $REPO at $REF not ZipWinner?). Nothing was installed."
    top="$work/src/$name"
    [ -f "$top/terminal/zipwinner/__main__.py" ] || die "the archive has no terminal/zipwinner: $REPO at $REF is not ZipWinner. Nothing was installed."
    find "$top" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
    version=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$top/terminal/zipwinner/__init__.py" | head -1)
    version=${version:-unknown}
    dest="$ZW_HOME/app/$version"
    mkdir -p "$ZW_HOME/app"
    rm -rf "$dest.incoming"
    mv "$top" "$dest.incoming"
    rm -rf "$dest"
    mv "$dest.incoming" "$dest"
    ln -sfn "$dest" "$ZW_HOME/app/current"
    app="$ZW_HOME/app/current"
    say "  ZipWinner $version: $dest"
  fi

  # ---- 4. the models folder, the command, the menu entry
  mkdir -p "$MODELS" "$BIN_DIR"
  if [ ! -f "$MODELS/README.txt" ]; then
    cat > "$MODELS/README.txt" <<'EOF'
Put your models here, one folder per model (or the files right here):

  Qwen4-35B-A3B-Uncensored-GGUF/
      Qwen4-35B-A3B-Uncensored-<quant>.gguf          the model (all parts, when it is split: -00001-of-0000N.gguf ...)
      mmproj-<...>.gguf                              the picture reader (vision); found and used by itself

Download: https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/tree/main
Then start ZipWinner (zipwinner) and press r to look again.
ZipWinner writes what the engine needs once, into the hidden folder .zipwinner/ here (about the size of the model).
EOF
  fi
  cat > "$work/zipwinner" <<EOF
#!/bin/sh
# ZipWinner, written by its installer. ZIPWINNER_MODELS: the models folder; ZIPWINNER_PYTHON: the Python it runs on.
APP="$app/terminal"
PY="\${ZIPWINNER_PYTHON:-$py}"
[ -x "\$PY" ] || PY=python3
: "\${ZIPWINNER_MODELS:=$MODELS}"
export ZIPWINNER_MODELS
exec "\$PY" -c 'import sys; sys.path[0] = sys.argv.pop(1); from zipwinner.__main__ import main; raise SystemExit(main(sys.argv[1:]))' "\$APP" "\$@"
EOF
  chmod +x "$work/zipwinner"
  mv -f "$work/zipwinner" "$BIN_DIR/zipwinner"
  if [ "${ZIPWINNER_DESKTOP:-1}" != 0 ]; then
    apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
    mkdir -p "$apps"
    cat > "$apps/zipwinner.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=ZipWinner
Comment=Serve a local model at http://this-computer:8080/v1
Exec=$BIN_DIR/zipwinner
Terminal=true
Categories=Development;Utility;
EOF
  fi

  # ---- 5. it starts
  out=$("$BIN_DIR/zipwinner" --version 2>&1) || die "ZipWinner was installed but does not start: $out"
  say "  $out: ok"
  say ""
  say "Installed. Put the model's .gguf files (and its mmproj-*.gguf) in: $MODELS"
  case ":$PATH:" in
    *":$BIN_DIR:"*) say "Then run: zipwinner" ;;
    *) say "Then run: $BIN_DIR/zipwinner"
       say "  (or open a new terminal and type zipwinner; if that is not found, add this line to ~/.profile: export PATH=\"$BIN_DIR:\$PATH\")" ;;
  esac
}

main "$@"

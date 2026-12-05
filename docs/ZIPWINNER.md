# ZipWinner

ZipWinner is a small loader for one job: serve **Qwen4-35B-A3B GGUF** models (for example
[OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/tree/main))
on your own graphics cards, at an OpenAI- and LM Studio-compatible address, with pictures. It runs on Strata's engine and server.

You start it with one command, `zipwinner`, and everything happens in the terminal: pick a model, change settings, start the
endpoint, and watch it work.

It was made for this computer, and it works the same on other Linux PCs with a card Strata supports:

| Part | This computer |
| --- | --- |
| CPU | AMD Ryzen 5 3600 (6 cores, 12 threads) |
| RAM | 64 GB |
| Graphics | 2 x AMD Radeon RX 6800 (16 GB each, gfx1030) |
| System | Linux Mint (MATE), x64 |

## Install

Open a terminal and paste this line:

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://raw.githubusercontent.com/thisismynewfmail-ui/zipwinner/main/install.sh -o install.sh && sh install.sh
```

It needs no administrator rights and changes nothing outside your home folder. In order, it:

1. checks the computer (Linux x86_64, your graphics cards, and whether you may use the AMD compute device);
2. installs Strata's Terminal with Strata's own installer, which checks the download against Strata's signed release feed.
   ZipWinner runs on the Python that comes with it. If Strata's Terminal is already installed, this step is skipped;
3. downloads ZipWinner into `~/.local/share/zipwinner/app`;
4. makes the models folder `~/ZipWinner/models`, the `zipwinner` command in `~/.local/bin`, and a ZipWinner entry in the menu;
5. checks that ZipWinner starts.

Then start it:

```sh
zipwinner
```

If the terminal says `zipwinner: command not found`, open a new terminal (Linux Mint adds `~/.local/bin` to the path when it
exists at login), or run `~/.local/bin/zipwinner`.

**One time, for AMD cards:** your user must be allowed to use the cards' compute device. If the installer or ZipWinner says
"cannot open /dev/kfd", run this once, then log out and back in:

```sh
sudo usermod -aG render,video $USER
```

The engine brings its own HIP (ROCm) runtime. You need only the `amdgpu` driver that comes with the Linux kernel.

Installer settings (all optional, put them before `sh install.sh`, for example `ZIPWINNER_REF=v1.0.0 sh install.sh`):
`ZIPWINNER_REF` (the branch, tag or commit to install, default `main`), `ZIPWINNER_MODELS` (the models folder),
`ZIPWINNER_SHA256` (the checksum the download must have), `ZIPWINNER_STRATA=update` (install Strata's Terminal again).
Run `sh install.sh` inside a copy of this repository and it installs that copy instead of downloading one.

## Put the model in place

Download the model's files from Hugging Face and put them in the models folder. One folder per model is tidy:

```
~/ZipWinner/models/
    Qwen4-35B-A3B-Uncensored-GGUF/
        Qwen4-35B-A3B-Uncensored-<quant>.gguf        the model (every part, when it is split: ...-00001-of-00002.gguf, ...)
        mmproj-<...>.gguf                            the picture reader: found and used by itself
```

Press **r** in ZipWinner to look again. ZipWinner reads every `.gguf` header, puts split parts together, and lists what it
found with its size, context and picture reader. A model ZipWinner cannot run (another architecture, a missing part) is listed
with the reason.

**Disk space.** The first start writes the engine's own copy of the model's main part (about the size of that part) into
`.zipwinner/` inside the models folder, once. The Plan tab shows how much it needs.

## The screen

| Left side (tabs) | What it holds |
| --- | --- |
| Models | The models found, with what was read from each file, and the Start, Stop, Prepare only, Speed test and Rescan buttons |
| Plan | What a start will do on this computer: the cards, the context, the speed switches, the sampling, the endpoint's addresses |
| Settings | Every setting, saved when you press Save settings (or Ctrl+S) and used again next time |
| Themes | Pick a theme, or make your own: change the colours, preview, save under a name, delete |
| Speed test | Runs real requests against the endpoint and shows what this computer does |
| Logs | Every line from ZipWinner, the server and the engine |

The narrower right side shows, while you work: the state (preparing, loading, ready, reading the prompt, streaming, failed),
the uptime, the endpoint's addresses, a loading bar while the model loads and while a long prompt is read, the speed now and on
average with a speed graph, the last answer's speeds, the draft layer's acceptance, each card's memory, use and temperature,
the answer being written (and the thinking, if you want it), and the newest log lines.

Keys: **s** start or stop, **p** prepare only, **b** speed test, **r** look for models again, **t** next theme, **Ctrl+S**
save settings, **q** quit (it stops the server first, so the cards' memory is free again).

## The endpoint

When the model is loaded, the endpoint answers at:

- `http://<this computer's address>:8080/v1` from other computers on your network (the Plan tab lists the addresses);
- `http://127.0.0.1:8080/v1` on this computer.

What apps can use:

| Kind | Routes |
| --- | --- |
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/responses` |
| LM Studio | `/api/v0/models`, `/api/v0/models/<id>`, `/api/v0/chat/completions`, `/api/v0/completions` (the answers carry LM Studio's `stats`, `model_info` and `runtime`) |
| Anthropic | `/v1/messages` |
| A chat page | `http://<address>:8080/` in a browser |

Embeddings (`/v1/embeddings`, `/api/v0/embeddings`) answer with a clear error: this server runs a chat model only.

**Pictures.** When an `mmproj-*.gguf` file is beside the model, pictures are on. Send them the OpenAI way, as `image_url`
parts (base64 `data:` URLs, `http(s)` URLs or a file path on this computer). JPEG, PNG, BMP and GIF go straight in; WebP, TIFF
and AVIF are converted first. The picture reader runs on the CPU by default, so the cards' memory stays for the model; you
can move it to a card in Settings.

**What ZipWinner reads from the GGUF and uses.** The architecture and every size the engine needs, the trained context
length, the tokenizer and its special tokens, the chat template (`tokenizer.chat_template`, and the named templates
`tokenizer.chat_template.<name>`), and the sampling settings the file carries (`general.sampling.*`, else a
`generation_config.json` beside the model). The endpoint uses the file's chat template and sampling for every request that
does not set its own. Settings can override each sampling value or pick another template; empty fields mean "the model's
own". When the file has no sampling values, the server uses the model card's (thinking: temperature 1.0, top-p 0.95, top-k 20;
no thinking: 0.7, 0.8, 20, presence penalty 1.5).

**An API key.** Off by default. Turn on "Require an API key" in Settings; ZipWinner makes one and shows it there. Apps send it
as `Authorization: Bearer <key>`.

**Firewall.** If another computer cannot reach the endpoint and Linux Mint's firewall is on, allow the port:
`sudo ufw allow 8080/tcp`.

## The two cards

ZipWinner splits the model's 40 layers between the two RX 6800 by layer: each card holds its own layers, and a token passes
through the first card, then the second. The card that drives your screen goes first and keeps 512 MiB more free, so the
desktop stays smooth; the last layers, the output and the draft layer sit on the other card. "Layer split" in Settings can
move the cut (for example `20`: layers 0-19 on the first card).

The model's per-layer embedding table stays in RAM (the engine reads it from the model file), so the cards hold the rest.
With the context on "auto", ZipWinner picks the largest context that keeps every weight on the cards; the Plan tab shows the
estimate, and the engine measures the cards itself when it starts.

**Which file.** Every weight on the cards is the fast case. The model's experts are most of it: 40 layers of 256 experts, about
32 billion weights. In a 4-bit file (Q4_K_M) they are about 18 GiB and fit on the two cards with room for context. In an 8-bit
file (Q8_0) they are about 32 GiB and do not fit, so part of every answer is read from RAM, which is slower. These sizes are
arithmetic from the model's shape, not measurements; the Plan tab shows the estimate for your file.

**Locked RAM.** The engine keeps a copy of the experts in RAM and locks it, so the cards can read it directly. On Linux the AMD
driver lets a program lock about half the RAM: about 31 GiB on a 64 GB PC. The engine locks until the driver refuses and, on
Linux, keeps nothing back. With an expert copy that large, the second card's buffers got nothing, and the start ended with
`mapped staging allocation failed [pinned-memory-exhausted]`. So ZipWinner locks at most 2 GiB under the driver's limit (29 GiB
on a 64 GB PC; the Plan tab shows it) and has the engine hold 640 MiB back while it locks. If a start still runs out, ZipWinner
starts once more with the engine's own value and saves that value in Settings > Graphics cards ("Locked RAM for the experts",
0 = auto). Experts that are not locked are read through a staging buffer, which is a little slower. The kernel option
`ttm.pages_limit` raises the driver's limit. That is a system setting; [STRIX_HALO.md](STRIX_HALO.md) shows the one Strata's
maintainers use on a 128 GB machine. ZipWinner reads the limit at each start.

## Speed

**What to expect.** Nobody has measured Qwen4-35B-A3B on RX 6800 cards yet, so ZipWinner gives no number for them. What is
measured, by Strata's maintainers ([QWEN4_35B.md](QWEN4_35B.md)), is two V100 16 GB cards with Q4_K_M:

| Two V100 16 GB, Q4_K_M, 256K context, int8 K/V | Measured |
| --- | ---: |
| One answer | 101.7 tok/s |
| One answer, with the draft layer (MTP) | 116.8 tok/s |
| 8 answers at once, in total | 218.5 tok/s |

A V100 reads its memory at 900 GB/s and an RX 6800 at 512 GB/s (the makers' specifications), and RX 6000 cards run Strata's
plain kernels. So 200 tokens per second for one answer is not expected on two RX 6800. The way to get the most tokens per
second in total is the **multi** speed profile: several answers at once (4 by default), which is what a busy endpoint serves.

**Measure it.** Start a model and press **b** (or run `zipwinner bench`). The speed test sends real requests through the
same route an app uses, with thinking off, and measures the time to the first token, the output speed of one answer, the
prompt reading speed (about 4,000 tokens), and, with the multi profile, the total speed of several answers at once. Every
result is saved in `~/.local/share/zipwinner/bench/`.

**What ZipWinner turns on for two RX 6800**, each switch with where it was measured:

| Setting | What it does | Measured |
| --- | --- | --- |
| Draft layer (MTP), 3 tokens per step | The model guesses ahead; the engine checks the guesses in one pass | 2x V100: +15 % one answer, +27 % agent turns ([QWEN4_35B.md](QWEN4_35B.md)) |
| `STRATA_SPLIT_OVERLAP=1` | Overlaps the hand-off between the two cards | 2x RX 7900 XTX: 53 to 70.1 tok/s on code ([MULTI_GPU.md](MULTI_GPU.md)) |
| `STRATA_HC_PERSIST=1` | One kernel for the hyper-connection read on RX 6000 | 2x RX 6900 XT: 2.8 % to 4.2 % less time per verify window ([AMD_HIP.md](AMD_HIP.md#rdna2-gfx1030)) |
| int8 context memory | Half the memory of fp16 | RTX A6000: KL 0.0070 against fp16, faster prompts ([QWEN4_35B.md](QWEN4_35B.md)) |
| Prompt chunk 2,048 tokens | The prompt path's buffers stay small on 16 GB cards, leaving room for context | 1.5 GB of buffers per card at 2,048 tokens ([MULTI_GPU.md](MULTI_GPU.md#limits)) |
| `STRATA_PIPED_CONCURRENT=1` (multi profile) | Answers keep streaming while another request's long prompt is read | 2x V100: 29-47 tok/s per writer during a long read, was 9-33 ([QWEN4_35B.md](QWEN4_35B.md)) |
| Picture reader on the CPU | Keeps the cards' memory for the model and its context | The reader used 916 MB of RAM and no video memory; 1.0 s for a picture and its answer on the maintainers' machine ([QWEN4_35B.md](QWEN4_35B.md)) |

None of these was measured on RX 6800 cards by Strata's maintainers. Each one can be turned off in Settings, so you can compare
with the speed test.

## Settings

Everything is saved in `~/.config/zipwinner/settings.json` and comes back the next time. A value that cannot be used (a
typo, a number out of range) is refused with a sentence at the top of the Settings tab, and the last good value stays.

| Group | Settings |
| --- | --- |
| Models | The models folder; start the last model when ZipWinner opens |
| Endpoint | Listen on every network or this computer only; the port (8080); require an API key; the key; the model id apps see; show the answer being written |
| Context and speed | Context (auto, 8K to 256K); context memory format (int8, fp16, k8v4, q4_0); speed profile (single or multi); requests at once (multi); the draft layer (on, auto, off), where it comes from (the model's own block, an MTP file beside it, or Qwen's base model as Strata's setup does) and tokens per step; the prompt chunk; the thinking effort for requests that name none |
| Graphics cards | Which cards; the layer split; video memory kept free per card; the locked RAM for the experts (0 = auto: 2 GiB under the driver's limit); overlap the cards' work; the RX 6000 hyper-connection kernel; pipeline windows (experimental on RX 6000) |
| Pictures | Pictures on or off; the reader on the CPU or a card; tokens per picture; which mmproj file |
| Sampling | Temperature, top-p, top-k, min-p, presence penalty, repetition penalty (empty: the model's own); the chat template (empty: the GGUF's own, `name:<x>` a named one in the GGUF, or a `.jinja` file) |
| Advanced | More engine options and environment variables, as typed |
| Screen | Show the model's thinking in the live output; log lines kept; how often the screen refreshes |

Changes to how the model runs take effect at the next start; ZipWinner says so when the server is running.

Themes are saved one file each in `~/.config/zipwinner/themes/`. ZipWinner has four of its own (zipwinner, zipwinner-light,
radeon, matrix), and Textual's built-in themes are offered too.

## Without the screen

| Command | What it does |
| --- | --- |
| `zipwinner` | The screen |
| `zipwinner serve [MODEL]` | Prepares and serves a model, printing the log; Ctrl+C stops it. `--port` and `--host` change the address for this run only |
| `zipwinner models` | Lists the models in the models folder |
| `zipwinner plan [MODEL]` | Shows what a start would do; changes nothing |
| `zipwinner bench` | The speed test against the running endpoint (`--slots`, `--rounds`, `--max-tokens`, `--json FILE`) |
| `zipwinner settings` | Where the settings are, and what they hold |
| `zipwinner --models-dir DIR` | Uses (and saves) another models folder |

`MODEL` is a model's key as `zipwinner models` lists it, or a part of its file name. Without one, the last model chosen is used.

## Files and folders

| Path | What is there |
| --- | --- |
| `~/ZipWinner/models/` | Your models (change it in Settings or with `ZIPWINNER_MODELS`) |
| `~/ZipWinner/models/.zipwinner/<model>/` | What the engine reads, written once per model: the trunk file, the pack and tokenizer, the draft layer, the run config |
| `~/.config/zipwinner/` | Settings and your themes |
| `~/.local/share/zipwinner/logs/` | The server's log and the engine's log per model |
| `~/.local/share/zipwinner/bench/` | Speed test results |
| `~/.local/share/strata/` | Strata's Terminal and the engine for your cards |

## When something goes wrong

| What you see | What to do |
| --- | --- |
| "cannot open /dev/kfd" | `sudo usermod -aG render,video $USER`, then log out and back in |
| "/dev/kfd is missing" | The amdgpu driver with compute support is not loaded: update the kernel in Linux Mint's Update Manager and restart |
| "no AMD or NVIDIA graphics card was found" | Check that the cards show in `lspci`; ZipWinner needs a card the engine supports |
| The model and context do not fit | Choose a smaller context or the k8v4 or q4_0 context memory format; the engine keeps experts that do not fit in RAM, which is slower |
| "mapped staging allocation failed [pinned-memory-exhausted]" | The AMD driver gave the engine no more locked RAM. ZipWinner starts once more with less locked and keeps the value that works; you can set it in Settings > Graphics cards > "Locked RAM for the experts" (see [Locked RAM](#the-two-cards)) |
| The server log says "Address already in use" | Another program uses port 8080: stop it, or change the port in Settings |
| Other computers cannot connect | Listen on "every network" in Settings, and allow the port in the firewall (`sudo ufw allow 8080/tcp`) |
| The server stopped | The Logs tab and `~/.local/share/zipwinner/logs/` have its last lines |

## Remove ZipWinner

```sh
rm -rf ~/.local/share/zipwinner ~/.config/zipwinner ~/.local/bin/zipwinner ~/.local/share/applications/zipwinner.desktop
```

Your models folder stays. Delete `~/ZipWinner/models/.zipwinner` to free the prepared files. Strata's Terminal and the engine are in
`~/.local/share/strata`, with the `strata` command in `~/.local/bin`: remove them too if nothing else uses them.

## For developers

ZipWinner's code is in `terminal/zipwinner/`: `gguf_scan.py` (the GGUF reader and the models folder), `hardware.py` (the cards,
CPU and RAM, read from `/sys`), `plan.py` (cards, context, switches and the run config), `prepare.py` with `trunk.py` and
`mtp_build.py` (the files the engine reads, from any number of shards), `runner.py` (the server process and its live state),
`bench.py` (the speed test), `app.py` (the screen) and `__main__.py` (the command). The LM Studio routes are
`terminal/serve/server_parts/lmstudio.py`, opt-in through the run config's `lmstudio_api` key, so Strata's own server behaves as
before unless a run config asks for them.

Tests: `python -m pytest terminal/tests/zipwinner terminal/serve/test_lmstudio_api.py` (from `terminal/`; no GPU, no model).

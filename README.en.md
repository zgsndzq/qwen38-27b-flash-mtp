# Qwen3.8-27B-Flash-MTP

A 27B ternary model (Bonsai 2.5 base) with the MTP draft head inside the same gguf.
5.80 GB — the whole model stays resident on an **8 GB** card.

The engine is a fork of `PrismML-Eng/llama.cpp`; upstream cannot run this model
(the `PTQ1_0` tensor type and the MTP draft context exist only here).

> 中文：`README.md`

## Download

| From | What |
|---|---|
| [Hugging Face](https://huggingface.co/SuperLogic/Qwen3.8-27B-Flash-MTP-V2-GGUF) | weights: `Qwen3.8-27B-Flash-MTP-V2.gguf`, `mmproj-Qwen3.8-27B-Q8_0.gguf` |
| [Releases](https://github.com/zgsndzq/qwen38-27b-flash-mtp/releases) | `qwen38-27b-flash-mtp-win64-<commit>.zip`: binaries + CUDA runtime |
| [Source](https://github.com/zgsndzq/llama.cpp-qwen38-flash) | engine source, only if you build it |

## Run

1. unzip
2. put both gguf files into `weights\`
3. double-click `llmserver.bat`

It is up when you see:

```
listening on http://127.0.0.1:18080
```

Open `http://127.0.0.1:18080`, or use `llmchat\llmchat.bat`.

Needs an NVIDIA driver and 8 GB of VRAM. **Keep `config/features.ini`** — the 24k shortlist,
tiered KV and probabilistic drafting all live there; without it the engine behaves like
upstream.

## Config

`llmserver.bat` reads `config/llmserver.json`. The parts you touch:

```json
"model": "Qwen3.8-27B-Flash-MTP-V2.gguf",
"port": 18080,
"ctx": 131072
```

To use different weights, change `model` and keep the file name equal to the one in `weights\`.

**Older Bonsai 2 model**: change `CONFIG` in `llmserver.bat` to `config/server.v1.json`; that
profile sits next to it.

## Build it yourself

```bat
code\_build_inc.bat
```

Output lands in `build\src\bin`. A cold full build takes 10–15 minutes; `GGML_CUDA_FA_SLIM`
is on by default, so only the five FA combinations this build uses are compiled. Stop the
server first (`taskkill /F /IM llama-server.exe`), or the dll stays locked.

## Provenance

Qwen3.8-27B → PrismML Ternary Bonsai 2.5 → this repo (header metadata rewritten, no tensor
touched). Apache 2.0, engine MIT. **Attribution**: Created using Bonsai by Prism ML.

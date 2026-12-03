# colab-inference

Run **Qwen3.8-27B (dense)** on a free **Colab T4** as an OpenAI-compatible API, and use it from **opencode** on a Mac for agentic coding. Built to survive Colab restarts: one click brings it back at the same URL.

> 🚧 Work in progress: being benchmarked and tuned on a T4. Numbers and defaults will be filled in below.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShubhamPhapale/colab-inference/blob/main/Qwen3.8-27B-Colab-Server.ipynb)

## Stack
- **llama.cpp `llama-server`**, built for sm_75 (the official CUDA binaries skip the T4). The build is published as a GitHub Release here, so a restart only downloads it.
- **bartowski/Qwen3.8-27B-GGUF**, IQ3_XS quant (12.8 GB), with MTP speculative decoding.
- **ngrok static domain** for a stable HTTPS URL. Falls back to a Cloudflare quick tunnel (random URL) if ngrok isn't configured.

## Files
| File | What |
|---|---|
| `Qwen3.8-27B-Colab-Server.ipynb` | Open in Colab → Run all. Pulls the latest `qwen_colab_server.py` from this repo. |
| `qwen_colab_server.py` | Download, start, tunnel, supervise (auto-restart). |
| `opencode.jsonc` | Mac opencode config → `~/.config/opencode/opencode.jsonc` |
| `scripts/build_llama_sm75.sh` | Rebuild the sm_75 llama.cpp binary (e.g. to bump the llama.cpp version). |

# colab-inference

Run **Qwen3.8-27B (dense)** on a free **Google Colab T4** as a private, OpenAI-compatible API, and use it from **opencode** on your Mac for agentic coding. Restarts are one click: same URL, same key, nothing to change on the Mac.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShubhamPhapale/colab-inference/blob/main/Qwen3.8-27B-Colab-Server.ipynb)

> 🚧 Benchmarks and final tuned defaults (context size, batch size) are still being measured on a T4. See [Performance](#performance).

## How it works

```
Mac: opencode ──HTTPS + API key──▶ https://<your-domain>.ngrok-free.app ──tunnel──▶ Colab T4: llama-server (Qwen3.8-27B)
```

- **llama.cpp `llama-server`**, built for the T4's sm_75. The official CUDA binaries skip sm_75, so the build is published as a [Release](../../releases) here and a restart just downloads it.
- **[bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF)**, IQ3_XS quant (12.8 GB): the largest that leaves room for a usable context on the 15 GB T4. Q4 quants don't fit. MTP speculative decoding is on.
- **ngrok free static domain**: a stable HTTPS URL. Without ngrok it falls back to a Cloudflare quick tunnel, whose URL changes on every restart.
- **Supervisor**: the notebook cell keeps running and restarts llama-server or the tunnel if either dies. If a config fails to load it falls back step by step (MTP off, then a smaller context).

## One-time setup (about 5 min)

1. **ngrok**: sign up free at [ngrok.com](https://ngrok.com). Copy your [authtoken](https://dashboard.ngrok.com/get-started/your-authtoken), and claim your free static domain under **Domains**.
2. **API key**: on your Mac run `openssl rand -hex 32` and copy the output.
3. **Colab Secrets**: open the notebook (badge above) and click 🔑 in the left sidebar. Add these, with **Notebook access** on:

   | Secret | Value |
   |---|---|
   | `QWEN_API_KEY` | the key from step 2 |
   | `NGROK_AUTHTOKEN` | your ngrok authtoken |
   | `NGROK_DOMAIN` | e.g. `your-name.ngrok-free.app` |
   | `HF_TOKEN` | optional: faster Hugging Face downloads |

   Secrets are tied to your Google account and survive every restart.
4. **Runtime → Change runtime type → T4 GPU.**
5. **Mac**:
   ```bash
   echo 'export COLAB_QWEN_KEY="<the key from step 2>"' >> ~/.zshrc && source ~/.zshrc
   mkdir -p ~/.config/opencode
   curl -fsSL https://raw.githubusercontent.com/ShubhamPhapale/colab-inference/main/opencode.jsonc -o ~/.config/opencode/opencode.jsonc
   # edit the file: replace YOUR-NGROK-DOMAIN with your domain
   ```

## Daily use

1. Open the notebook → **Runtime → Run all**.
2. Wait for the `READY` banner, a few minutes (mostly the 12.8 GB model download).
3. Check from the Mac: `curl https://<your-domain>/v1/models -H "Authorization: Bearer $COLAB_QWEN_KEY"`
4. Run `opencode` in your project.

**If Colab disconnects:** Run all again. Same URL, same key; opencode just retries.

### Keeping the Colab session alive
- Free Colab disconnects after a period without **browser interaction**, roughly 90 min, and caps sessions at about 12 h, often less. A running cell or API traffic does not count as interaction.
- Keep the Colab tab open and look at it now and then. Don't let the laptop sleep.
- If Colab shows **"GPU idle, switch to standard runtime?"**: click **Close**. Never switch, because that wipes the VM.
- Use it while you're actively coding. Unattended 24/7 serving or auto-clicker scripts go against Colab's free-tier rules and can get your account restricted. For long unattended runs, Colab Pro+ (background execution) is the supported option.

## Security: only you can use your GPU

- Every request must carry your `QWEN_API_KEY`. Anything else gets `401 Unauthorized`.
- A 256-bit random key (`openssl rand -hex 32`) can't be guessed.
- API only: the built-in web chat UI and the metrics endpoint are disabled.
- HTTPS end to end through ngrok.
- Keep the key in Colab Secrets and your Mac's shell profile only. **Never commit it to this repo.**
- If it leaks: change `QWEN_API_KEY` in Colab Secrets and `COLAB_QWEN_KEY` on the Mac, then Run all. The old key stops working.

## What survives a Colab restart

| Thing | Lives in | After a restart |
|---|---|---|
| Code, notebook, configs | this repo | pulled fresh on every Run all |
| sm_75 llama.cpp binary | this repo's Releases | downloaded in seconds |
| Model (12.8 GB) | Hugging Face | re-downloaded, about 4 min |
| Key, ngrok token, domain | Colab Secrets | kept |
| Anything in `/content`, logins | the VM | **gone** (not needed) |

## Tuned for agentic coding
- Two server slots sharing one KV pool, so opencode's side requests (titles, summaries) don't evict the main session's prompt cache.
- Host-RAM prompt cache, plus llama.cpp context checkpoints for this hybrid-attention model.
- Reasoning effort `low` by default, because thinking tokens are slow on a T4. Raise `REASONING` in the script for harder tasks.
- Qwen's recommended sampling: temp 0.6, top_p 0.95, top_k 20.

## Performance
_To be filled in with measurements on a T4._

## Files
| File | What |
|---|---|
| `Qwen3.8-27B-Colab-Server.ipynb` | Open in Colab → Run all. Pulls the latest `qwen_colab_server.py` from this repo. |
| `qwen_colab_server.py` | Download, start, tunnel, supervise. Settings at the top. |
| `opencode.jsonc` | Mac opencode config → `~/.config/opencode/opencode.jsonc` |
| `scripts/build_llama_sm75.sh` | Rebuild the sm_75 binary, e.g. to move to a newer llama.cpp. |

## Troubleshooting
- Logs on Colab: `/content/llm/logs/llama-server.log`, `/content/llm/logs/tunnel.log`
- `401` from the Mac: `COLAB_QWEN_KEY` doesn't match the `QWEN_API_KEY` secret.
- ngrok `ERR_NGROK_...`: check `NGROK_AUTHTOKEN` / `NGROK_DOMAIN`. Only one ngrok session per free account, so close other ngrok sessions.

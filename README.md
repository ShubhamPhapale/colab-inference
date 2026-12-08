# colab-inference

Run **Qwen3.8-27B (dense)** on a free notebook GPU (**Google Colab T4**, also Kaggle 2×T4, L4, A100, and experimentally Kaggle's TPU v5e-8) as a **private API**, and use it for agentic coding from your computer (macOS, Linux or Windows) with **opencode**, **Claude Code**, **Codex** or **pi**. Restarts are one click: with ngrok it's the same URL and key, so nothing changes on your computer.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShubhamPhapale/colab-inference/blob/main/Qwen3.8-27B-Colab-Server.ipynb)

## How it works

```
Your computer: opencode / Claude Code / Codex / pi ──HTTPS + API key──▶ https://<your-domain>.ngrok-free.app ──▶ notebook GPU: llama-server
```

- **[llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`**: the best engine for a T4. vLLM and SGLang can't fit a 27B model in 15 GB, and ExLlama needs newer GPUs. It serves three APIs at once:
  - `/v1/chat/completions`: OpenAI Chat, for opencode and pi
  - `/v1/messages`: Anthropic, for Claude Code
  - `/v1/responses`: OpenAI Responses, for Codex
- **Official prebuilt llama.cpp binary.** On a T4 the NVIDIA driver compiles its kernels on first start (about 1–3 min); nothing else to build.
- **[bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF)**, with the quant chosen automatically for your GPU (below).
- **MTP speculative decoding**: the model's built-in draft head roughly **doubles generation speed**.
- **ngrok free static domain**: the same HTTPS URL forever. If the ngrok secrets are missing or ngrok won't connect, the notebook says why and falls back to a Cloudflare quick tunnel. That URL changes every restart; `qurl <url>` on your computer switches every client to it.
- **Supervisor**: the notebook cell stays running and restarts the server or the tunnel if either dies. Before READY it sends one real request, so a setting that only fails on first use counts as a failed start. If the server crashes twice within 15 min, it moves on to the next setting (MTP off, then a smaller context), and it prints the log lines that explain the crash. The same request measures speed once: the READY banner shows prompt and generation tok/s.

### Adapts to the hardware it lands on
The script reads the GPUs, then picks the best quant and context that fit. It uses the model's real memory math (16 of 64 layers are full attention, about 35 KB of KV cache per token), calibrated on a T4.

| Where | GPU | Picks | Status |
|---|---|---|---|
| Colab free | 1× T4 15 GB | IQ3_XS, **48k** context | ✅ measured below |
| Kaggle | 2× T4 | Q4_K_M, 128k context | runs; fix for GPU 1 running out of memory not yet confirmed |
| Kaggle | P100 16 GB | IQ3_XS, 64k context | planned, not yet run |
| Colab Pro | L4 24 GB | Q4_K_M, 128k context | planned, not yet run |
| Colab Pro | A100 | Q8_0, 128k context | planned, not yet run |
| Kaggle | TPU VM v5e-8 | bf16 via vllm-tpu, 256k context | experimental, not yet run |

**TPU (Kaggle TPU VM v5e-8, experimental):** llama.cpp can't run on TPUs, so there the script serves the full bf16 weights (~55 GB) with [vllm-tpu](https://github.com/vllm-project/tpu-inference), 8-way tensor parallel. It installs **vllm-tpu 0.34.0**, a tested version, so the compiled graphs saved earlier (below) keep matching. `QWEN_VLLM_TPU=latest` takes the newest release on PyPI, or set a version; the first start of a new version compiles again. There is no fallback to another version: 0.28.0, the version the recipe was tested on, died on its first request at both 262k and 131k context (December 2026). A failed install is retried instead, with longer network timeouts. The recipe follows [ARahim3/kaggle-tpu-lab](https://github.com/ARahim3/kaggle-tpu-lab), without its MTP patch, so MTP is off. It serves **one request at a time, with prefix caching on** (each turn only reads what is new); other requests wait in vLLM's queue. With prefix caching on, vllm-tpu mixes up this model's requests that run together, so most of them stop after a few tokens or come back garbled (tested on 0.34.0, December 2026; [tpu-inference #3735](https://github.com/vllm-project/tpu-inference/issues/3735)). `QWEN_TPU_SEQS=4` serves 4 at once with prefix caching off instead, so every turn re-reads the whole conversation (about 5 s per 50k tokens); start-up then sends 4 requests together, checks every answer, and falls back to one at a time if any is wrong. Same secrets, same URL and key, nothing changes on your computer. Kaggle gives about 20 TPU hours a week, with 9 h sessions.

**TPU start-up time.** Two steps are slow, and both can be skipped:
- **The ~55 GB weight download** (34 min at 27 MB/s in one run). On Kaggle, attach a copy of the weights instead: *Add Input → Models →* `dangkhoa2016/qwen-qwen3-8-27b` (Transformers, default), an unofficial mirror whose 18 safetensors files are byte-identical to Hugging Face's. The script finds any attached folder whose files match Hugging Face's names and sizes, checks each file's SHA-256 against Hugging Face's, downloads any that differ, and takes the small files (config, tokenizer) from Hugging Face. `QWEN_VERIFY_WEIGHTS=0` skips the check.
- **Compiling the TPU graphs** (20–40 min). With an `HF_TOKEN` that has **write** access, the compiled graphs are saved to a private Hugging Face repo (`<your HF user>/qwen-tpu-xla-cache`, one folder per vllm-tpu version, uploaded every 5 min while compiling) and loaded at later starts.

The weights, the vllm-tpu install and the compiled graphs are fetched at the same time, and the log gives each step's time.

**Startup** (Kaggle 2× T4, measured before the native build: ~7 min from the cell starting to READY): the model download (17.4 GB, ~1 min 40 s at ~175 MB/s), reading it onto the GPUs (~1 min 15 s), then the first request. With llama.cpp's official build, the first request is where the NVIDIA driver compiles GPU code for the T4: the 1,423-token test prompt took 118 s the first time and 5.9 s the second, in every new session. So the script uses a llama.cpp build with native code for the T4, made by [`.github/workflows/llama-build.yml`](.github/workflows/llama-build.yml) (llama.cpp's own release build, with the T4 added; release `llama-<tag>-native`), and falls back to the official build if that isn't there. With it, expect about 3½ min of script time. The model download is the floor: it runs with `HF_XET_HIGH_PERFORMANCE=1`, and the log shows its time and speed. The supervisor log shows each phase: `model downloaded in`, `model loaded in`, `test request answered in`.

**Two GPUs (Kaggle 2× T4):** llama.cpp puts half the layers on each GPU, so while it generates, one GPU works and the other waits, taking turns token by token. Generation speed is that of one T4; the second GPU's memory is what makes Q4_K_M with 128k context fit. Reading a long prompt can keep both busy (pipeline parallelism: GPU 0 reads the next 2048 tokens while GPU 1 finishes the last), if its extra buffers fit. The official build's 4 copies didn't (*"retrying without pipeline parallelism"* in `llama-server.log`); the native build keeps 2. The supervisor log says which you got: `both GPUs read prompts together` or `one GPU at a time reads prompts`.

Slow GPUs (T4/P100) are capped at Q4_K_M: bigger quants cost much more speed than they add quality. Override with env vars: `QWEN_QUANT=Q4_K_M`, `QWEN_CTX=32768`, `QWEN_REASONING=medium`, `QWEN_TPU_SEQS=1` (and `QWEN_LOG_DIR`, see [Logs](#logs)).

## Performance (measured, Colab T4, IQ3_XS, 48k context)

| | |
|---|---|
| Generation, **with MTP** | **12–13.6 tok/s** (6.2 tok/s without MTP) |
| Prompt processing | 190–270 tok/s |
| Follow-up turn on a 25k-token conversation (cached) | **~6 s** before it starts answering |
| Same 25k prompt from scratch | ~2 min |
| Full 48.6k-token prompt | ran fine, no out-of-memory error |
| VRAM | 14.7 / 14.9 GB |
| Start, model and kernels already on disk | ~1.5–2 min |
| Start on a fresh runtime | ~8–10 min (4 min model download + kernel compile + load) |
| Tool calls via chat, messages, responses | ✅ all correct, also through the tunnel |

**Why not faster?** A dense 27B model reads all 12.8 GB of weights for every generated token. The T4 has 320 GB/s of memory bandwidth and a 70 W power cap, which holds it around 950–1140 MHz instead of 1590 MHz. That puts the ceiling at roughly 7 tok/s for plain decoding, and MTP doubles it. Agentic coding mostly waits on prompt processing, and that's handled by prompt caching: after the first turn, each step only processes the new tokens. For more speed you need a bigger GPU (L4/A100), and the script then picks better settings by itself.

### Tuned for agentic coding
- Two server slots sharing one KV pool, so side requests (titles, summaries) **don't evict the main session's prompt cache**. Verified: a follow-up turn reused 24,933 of 24,961 tokens after a side request.
- 8-bit KV cache plus flash attention: twice the context per GB. A host-RAM prompt cache adds more headroom.
- Prompt batch size 2048 when it fits, else 1024, for faster prompt processing. With several GPUs, the last one gets fewer layers, because it also holds the output layer and MTP's working memory.
- Reasoning effort `medium` by default, a balance between answer quality and thinking time on a T4. See [Thinking level](#thinking-level).
- Qwen's recommended sampling: temp 0.6, top_p 0.95, top_k 20.

### Thinking level
Qwen3.8 has three levels: `low`, `medium` (default here) and `xhigh`. Both servers use [`templates/qwen3.8-27b.jinja`](templates/qwen3.8-27b.jinja): Qwen's template, which also accepts other clients' names (`high`/`max` → `xhigh`, `minimal`/`none` → `low`) and extra system messages, so Claude Code and Codex work. All four clients start at `medium`; switching is per client, below. Set it per request with `reasoning_effort`, or change the server's default with `QWEN_REASONING` (GPU).

## One-time setup (about 5 min)

1. **ngrok**: sign up free at [ngrok.com](https://ngrok.com). Copy your [authtoken](https://dashboard.ngrok.com/get-started/your-authtoken) and claim your free static domain under **Domains**.
2. **API key**: run `openssl rand -hex 32` (Windows PowerShell: `-join ((1..32) | % { '{0:x2}' -f (Get-Random -Max 256) })`) and copy the output.
3. **Notebook secrets**: these are tied to your account and survive every restart. Add the following:

   | Secret | Value |
   |---|---|
   | `QWEN_API_KEY` | the key from step 2 |
   | `NGROK_AUTHTOKEN` | your ngrok authtoken |
   | `NGROK_DOMAIN` | e.g. `your-name.ngrok-free.app` |
   | `HF_TOKEN` | optional: faster Hugging Face downloads. TPU: give it **write** access, so compiled TPU graphs are kept between sessions (later starts skip 20–40 min of compiling) |
   | `TAILSCALE_AUTHKEY` | optional: run several servers at once, see [Several servers](#several-servers-at-once-optional) |

   - **Colab:** 🔑 in the left sidebar. Turn on **Notebook access** for each secret.
   - **Kaggle:** Add-ons → Secrets. Also turn on Settings → Internet and set the Accelerator to **GPU T4 x2** (or **TPU VM v5e-8**, see above). For each secret, tick **Attached** for this notebook.
4. **GPU runtime**: on Colab, Runtime → Change runtime type → **T4 GPU**.
5. **Your computer**, once: run the setup script below. It asks for your ngrok domain and the key from step 2.

## Use it from your computer

### Which client?
Every request carries the client's own instructions and tool definitions. Measured with a one-line prompt on a T4 (49k context); installed skills and project files add more:

| Client | Fixed prompt | Share of 49k | Notes |
|---|---|---|---|
| [pi](https://pi.dev) | 2.2k tokens | 4% | 4 tools; runs commands without asking for approval |
| [Codex](https://github.com/openai/codex) | 7.3k | 15% | Thinking level set per launch |
| [Claude Code](https://docs.anthropic.com/en/docs/claude-code) | 11.9k | 24% | Most tools (sub-agents, web, plans) |
| [opencode](https://opencode.ai) | 12.2k | 25% | Ctrl+T switches thinking level |

On a T4 the lean clients compact less often and restart faster after compaction; on bigger GPUs (128k+) the difference matters little.

### Fast path: one command sets up all four clients
Install the clients you want ([opencode](https://opencode.ai), [Claude Code](https://docs.anthropic.com/en/docs/claude-code), [Codex](https://github.com/openai/codex), [pi](https://pi.dev)), then:

macOS / Linux:
```bash
git clone https://github.com/ShubhamPhapale/colab-inference ~/colab-inference
bash ~/colab-inference/clients/setup.sh     # asks for your ngrok domain (or server URL) + API key
```
Windows (PowerShell):
```powershell
git clone https://github.com/ShubhamPhapale/colab-inference $HOME\colab-inference
powershell -ExecutionPolicy Bypass -File $HOME\colab-inference\clients\setup.ps1
```
Then open a new terminal:
```bash
qcheck        # lists the servers that answer, once the notebook says READY
qopencode     # opencode on your server (plain `opencode` unchanged)
qclaude       # Claude Code on your server (plain `claude` unchanged)
qcodex        # Codex on your server (plain `codex` unchanged)
qpi           # pi on your server (plain `pi` unchanged)
qurl <url>    # the notebook printed a different URL? point every client at it
```
What it does:
- Stores the key and URL in one place that every client reads: `~/.config/colab-qwen/env` (readable only by you, loaded from `~/.zshrc` or `~/.bashrc`), or on Windows your user environment variables `COLAB_QWEN_URL` and `COLAB_QWEN_KEY`.
- Leaves your own client configs alone: each shortcut passes the Qwen settings for its own launch only (opencode through `OPENCODE_CONFIG`, Claude Code through environment variables, Codex through a separate profile, pi through its `--model` flag).
- Adds a `colab` profile to Codex in its own file, `~/.codex/colab.config.toml`, so your default Codex model stays the default.
- Adds a `colab` provider to pi's `~/.pi/agent/models.json`, keeping your other providers.
- Adds the `qopencode`, `qclaude`, `qcodex`, `qpi`, `qcheck`, `qservers`, `qurl` and `qctx` shortcuts (on Windows, to your PowerShell profile). Each launch asks the server for its context size, so moving to a bigger GPU needs no changes on your computer.
- Windows: if PowerShell blocks profile scripts, the script prints the one command that allows them.

Re-run it any time to change the key or domain. Press Enter to keep the current value. Re-running also refreshes the shortcuts and configs; a file of yours (shell profile, Codex or pi config) is backed up only when the setup actually changes it. Non-interactive: `QWEN_URL=... QWEN_KEY=... bash setup.sh` (Windows: set `$env:QWEN_URL` and `$env:QWEN_KEY` first).

Manual setup for each client:

The `READY` banner in the notebook prints the URL and the context size. The configs below read the URL from `COLAB_QWEN_URL` (no `/v1`) and the key from `COLAB_QWEN_KEY`, so export both in your shell profile.

### opencode
```bash
OPENCODE_CONFIG=~/colab-inference/clients/opencode.jsonc QWEN_CTX=49152 opencode
```
opencode merges this file into your own config for that launch, and fills in the URL, key and context size from the environment.
Thinking level: **Ctrl+T** cycles the `low` / `medium` / `xhigh` variants in the TUI (`opencode run --variant xhigh "..."` on the command line). With no variant picked, the server default applies (`medium`). Each variant is sent as `reasoning_effort`.

### Claude Code
`clients/claude-code.sh` points Claude Code at the server through its Anthropic-compatible API. Use it per-terminal, so your normal Claude login is untouched:
```bash
echo 'qclaude() { ( source ~/colab-inference/clients/claude-code.sh && claude "$@" ) }' >> ~/.zshrc && source ~/.zshrc
qclaude
```
Claude Code's own system prompt and tools take a big chunk of the 48k context, so expect more frequent auto-compaction than with the other clients. The script also sets `CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192`: Claude Code holds back room for compaction based on it, and its 32k default left only 6.7k of a T4's context usable (`/context` shows the split). `qclaude` asks the server for its context size and sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to it, so Claude Code knows the real window. Without it, Claude Code assumes 1M tokens and never compacts. Set `QWEN_CTX` if your banner shows a different context.
Thinking level: `qclaude` starts at `medium`; change it in the session with `/effort`, or start with `qclaude --effort xhigh`. Claude Code's `high`/`max` map to Qwen's `xhigh`.

### Codex
Copy `clients/codex-colab.config.toml` to `~/.codex/colab.config.toml` and set your domain in it. Then run `codex -p colab -c model_context_window=49152`. It uses the Responses API. Current Codex reads profiles from `<name>.config.toml`, and it refuses to start if `config.toml` still contains a `[profiles.colab]` table, so remove that table if an older setup added it.
Thinking level: the profile sets `medium`; pick another per launch with `qcodex -c model_reasoning_effort=xhigh` (or `medium`). Codex's `/model` menu only lists its own models, so it can't switch Qwen's level there.

### pi
```bash
node ~/colab-inference/clients/pi-models.mjs ~/colab-inference/clients/pi.models.json "$COLAB_QWEN_URL" 49152
pi --model colab/qwen3.8-27b
```
The first line writes the `colab` provider from `clients/pi.models.json` into `~/.pi/agent/models.json` with your URL and context size; `qpi` repeats it on every launch for the server it picks.
Thinking level: `qpi` starts at `medium`; change it in the session with `/thinking`, or start with `qpi --thinking xhigh`. Only Qwen's three levels are offered. pi does not ask before running commands, so use it in projects you trust.

### Anything else
Any OpenAI- or Anthropic-compatible client works:
- base URL `https://<your-domain>/v1`
- model `qwen3.8-27b`
- API key `$COLAB_QWEN_KEY`

Quick check: `curl https://<your-domain>/v1/models -H "Authorization: Bearer $COLAB_QWEN_KEY"`

To give another client the same server choice, and the move to another server when one dies, start it with `qrun`. It picks the server, then runs your command with `QWEN_BASE_URL` (no `/v1`), `QWEN_API_KEY`, `QWEN_MODEL` and `QWEN_CTX` set:
```bash
qrun sh -c 'OPENAI_BASE_URL=$QWEN_BASE_URL/v1 OPENAI_API_KEY=$QWEN_API_KEY aider --model openai/$QWEN_MODEL'
qrun python my_agent.py      # a script of your own that reads QWEN_BASE_URL and QWEN_API_KEY
```

## Several servers at once (optional)
Run the notebook on Colab and on Kaggle (GPU or TPU) at the same time, and every client launch picks the best server that's up. Free ngrok has one URL, so only one server can hold it. Colab servers join your private [Tailscale](https://tailscale.com) network instead (free for personal use) and leave the ngrok URL to Kaggle. Kaggle can't run Tailscale: it stops any session that starts it, within about 20 seconds and before it even logs in (tested December 2026), so a Kaggle server always uses the ngrok URL.

One-time setup:
1. Create a free Tailscale account, install Tailscale on your computer and log in.
2. In the Tailscale admin console: **Settings → Keys → Generate auth key**, with **Reusable** and **Ephemeral** on (also **Pre-approved** if you turned on device approval). Keys last at most 90 days; then generate a new one.
3. Add it as the `TAILSCALE_AUTHKEY` secret in Colab (not needed in Kaggle, which ignores it).

Each Colab notebook then joins as `qwen-colab-<gpu>`, e.g. `qwen-colab-t4` (choose your own with `QWEN_NAME`), with no public URL. Kaggle is the `public` server. On your computer:
- `qcheck` lists every server that answers, best first.
- `qopencode`, `qclaude`, `qcodex`, `qpi` and `qrun` all go through one local router (below). Each launch gets a **home server**: the one with the fewest sessions, then one with room for a new session beside the conversations already cached there (so nobody's cache is pushed out), then the one with the most free room. So with Kaggle (131k) and Colab (49k) up, a first `qpi` runs on Kaggle and is told 131k, and a second `qpi` runs on Colab and is told 49k. The client is always told its home server's exact context, and its session runs there.
- Subagents and other new conversations of a launch go first to a server where they fit beside what is cached there, then to the least busy one. Only servers at least as large as the session's home qualify, for every client: clients give a subagent the session's context. So a session on the larger server keeps its subagents there, and a session on the smaller one can send them to the larger. After that, a conversation never changes server (only if its server dies): every turn reuses that server's cache. One that outgrows its server's context gets the server's "too long" error and the client compacts it (pi does), so the other server's caches are never disturbed. The session itself stays on its home server after it compacts, too.
- The router sizes requests from the servers' own token counts (each answer reports them), and its log shows each request's cache use: `server cache 28256 reused, 93 read` means only 93 tokens had to be read.
- `QWEN_SERVER=t4 qclaude` uses only servers whose name contains `t4`, for the session and its subagents (PowerShell: `$env:QWEN_SERVER='t4'`). `QWEN_SERVER=public` uses the ngrok URL, i.e. Kaggle.

**The router** ([`clients/qwen-router.py`](clients/qwen-router.py), Python 3.8+, standard library only) runs once per computer on `127.0.0.1:18091`. Nothing to install or start by hand on a new computer: `setup.sh` / `setup.ps1` copy it, and the first shortcut starts it. Without a working Python (a fresh Mac needs `xcode-select --install` or `brew install python`; Windows: python.org or `winget install Python.Python.3.12`), the shortcuts connect straight to the largest server instead, and setup says so. Each `qpi` gets its own provider entry in pi's `models.json` (`colab-<shell id>`, with its launch's address and context), so sessions running at the same time, and their subagents, never pick up each other's settings. The first shortcut starts it and it keeps running, doing nothing while idle (stop it with `curl -s 127.0.0.1:18091/router/quit`). It checks which servers are up when a shortcut starts, when a server stops answering, and every 5 minutes while requests come in, never while idle, so it doesn't use up free ngrok's monthly request quota. It keeps the servers' prompt caches working, which is what makes long agent sessions fast:
- **A conversation stays on the server that has it cached.** It recognises a conversation by its system prompt and first message, which stay the same on every turn, so each turn only costs reading the new part. It passes request bodies on byte for byte.
- **A new conversation goes where it disturbs nothing:** a subagent (from any client) or other new conversation goes, among servers at least as large as its session's home, first to one where it fits beside the conversations cached there (so none of them loses its cache), then to the one with the fewest sessions (a session counts for 20 minutes after its last request, a finished subagent for 3), then to the one with the most free memory. A request is never sent to a server too small for it while a bigger one is up (e.g. pi's compaction summary, which carries the whole history). A tiny side request (a title) doesn't count as a session.
- **A server never gets more than fits.** On a llama.cpp server, all requests running at once share one memory pool (the T4's 48k tokens). If they overflow it, the server fails every one of them with `Context size has been exceeded` and drops their caches. So the router lets a request through only while it fits alongside the ones already running, sized from the server's own token counts (each answer reports them), and otherwise holds it until there's room (up to 4 min, then `503`, which clients retry). A conversation waits for its own server rather than moving, because moving means re-reading it from scratch.
- **A conversation moves only if its server stops answering** (its notebook stopped, the runtime ended): to the best other server, without restarting the client. The new server reads the whole conversation once.
- A request that its server closes without any answer is sent once more (on some mobile networks the request may not fully arrive), and connections to tailnet servers use small packets for the same reason.

It needs Python 3.8+: built into Linux, part of the Xcode Command Line Tools on macOS (`xcode-select --install`), [python.org](https://www.python.org/downloads/) or `winget install Python.Python.3.12` on Windows. Without Python, or with `QWEN_ROUTER=0`, a shortcut connects straight to the best single server. Its log, one line per request with the conversation, the server, how long it waited, bytes each way and the status, is `~/.config/colab-qwen/router.log`. `curl -s 127.0.0.1:18091/router/status` shows the servers, what's running on each, and which conversation is where.

Traffic to tailnet servers goes directly over Tailscale: only your devices can reach them (the API key is still required), and it doesn't count against free ngrok's 1 GB and 20,000 requests a month. A stopped notebook drops off the tailnet within an hour. A Colab server without the `TAILSCALE_AUTHKEY` secret (or one that can't join) takes the ngrok URL as before. If two servers want ngrok, the second gets a Cloudflare URL: run `qurl <that URL>` on your computer to use it. Devices without Tailscale reach only the ngrok server.

## Daily use
1. Open the notebook (badge above) → **Runtime → Run all**.
2. Wait for `READY`.
3. Code from your computer.

**If it disconnects:** Run all again. Same URL, same key; your clients just retry.

### Keeping the Colab session alive
- Free Colab disconnects after a period without **browser interaction**, roughly 90 min, and caps sessions at about 12 h, often less. A running cell or API traffic doesn't count as interaction.
- Keep the Colab tab open and look at it now and then. Don't let the laptop sleep.
- If Colab shows **"GPU idle, switch to standard runtime?"**, click **Close**. Never switch: that wipes the VM.
- Use it while you're actively coding. Unattended 24/7 serving or auto-clicker scripts go against Colab's free-tier rules and can get your account restricted. For long unattended runs, Colab Pro+ (background execution) is the supported option.

## Security: only you can use your GPU
- Every request must carry your key. Anything else gets `401` (verified through the tunnel).
- A 256-bit random key (`openssl rand -hex 32`) can't be guessed.
- API only: the built-in web chat UI is disabled, so the root page returns `404`.
- HTTPS end to end.
- Keep the key in the notebook secrets and your computer's shell profile (or user environment variables) only. **Never commit it to this repo.**
- If it leaks: change `QWEN_API_KEY` and `COLAB_QWEN_KEY`, then Run all. The old key stops working.

## What survives a restart
| Thing | Lives in | After a restart |
|---|---|---|
| Code, notebook, client configs | this repo | pulled fresh on every Run all |
| llama.cpp | official GitHub release | downloaded in seconds |
| Model | Hugging Face | re-downloaded: ~1.5 min on Kaggle, ~4 min on Colab (TPU: ~55 GB) |
| Key, ngrok token and domain | notebook secrets | kept |
| Logs | the VM, or Google Drive with `QWEN_LOG_DIR` ([Logs](#logs)) | gone, unless on Drive |
| Anything else on the VM | the VM | gone, and not needed |

## Files
| File | What |
|---|---|
| `Qwen3.8-27B-Colab-Server.ipynb` | Open → Run all. Pulls the latest `qwen_colab_server.py` from this repo. |
| `qwen_colab_server.py` | Detect hardware → plan → download → serve → tunnel → supervise. Settings at the top. |
| `templates/qwen3.8-27b.jinja` | Chat template both servers use: Qwen's, with the changes listed in its header |
| `tests/` | pytest suite for the template, the script's pure functions and the router |
| `LICENSE` | MIT |
| `clients/opencode.jsonc` | opencode provider config, passed per launch as `OPENCODE_CONFIG` |
| `clients/claude-code.sh` | Claude Code environment variables |
| `clients/codex-colab.config.toml` | Codex `colab` profile (provider and model) |
| `clients/pi.models.json` | pi `colab` provider (model, thinking levels) |
| `clients/pi-models.mjs` | Writes that provider into pi's `models.json` with the server's URL and context |
| `clients/qwen-router.py` | Local router: each conversation on the server that has it cached, new ones on the idle server, never more than fits, moves if a server dies |
| `clients/setup.sh` | One-shot setup for all four clients, macOS and Linux |
| `clients/setup.ps1` | The same for Windows (PowerShell) |

## Logs
Every process writes its own log in `/content/llm/logs/` (on Kaggle, `/kaggle/tmp/llm/logs` or `/tmp/llm/logs`). Every line starts with UTC time to the millisecond, e.g. `2026-12-04T13:11:26.123Z`, so lines from different logs and from your computer line up.

| File | What's in it |
|---|---|
| `supervisor.log` | What the notebook did and when: each install and start step, `READY` with the URLs, restarts, failed public-URL checks. Every 5 min a status line: server, public URL, tailnet, busy slots, GPU memory and use, free RAM, load. |
| `llama-server.log` | The model server (`vllm.log` on a TPU). For each request: which slot took it, prompt processing progress, generation speed, and when it stopped. Each line also has its level (`I`/`W`/`E`). |
| `tunnel.log` | ngrok (one line per connection) or cloudflared. |
| `tailscale.log` | tailscaled, verbose, when `TAILSCALE_AUTHKEY` is set. |

A log over 50 MB is rotated to `<name>.log.1`. Three old copies are kept (`LOG_MAX_BYTES` and `LOG_KEEP` at the top of the script).

While the server cell runs, other cells in the notebook wait for it, so read the logs from the notebook's terminal (`tail -f /content/llm/logs/*.log`) or download them from the file browser. To see what happened around a time, e.g. 13:11 UTC, across all logs: `grep -h 'T13:11' /content/llm/logs/*.log | sort`.

**Keep logs after the runtime ends.** The VM's disk is deleted when a runtime ends. On Colab, put the logs on Google Drive instead: add a cell above the server cell and run it first:

```python
from google.colab import drive
drive.mount("/content/drive")
%env QWEN_LOG_DIR=/content/drive/MyDrive/qwen-logs
```

Drive writes in the background, so the last few seconds before a runtime is killed can be missing.

## Troubleshooting
- **Logs:** see [Logs](#logs). When the notebook prints `!! failed to load` or `!! server exited`, the lines under it are the part of `llama-server.log` that explains why.
- **Kaggle: secrets "not found" even though you added them:** in Add-ons → Secrets, tick **Attached** next to each one for this notebook.
- **Kaggle TPU: `jax sees 1 cpu device(s)` / `could not open the TPU`:** Kaggle sometimes starts a TPU session with no TPU attached. Stop the session and start it again.
- **`401` from your computer:** `COLAB_QWEN_KEY` doesn't match the `QWEN_API_KEY` secret.
- **ngrok `ERR_NGROK_...`:** check `NGROK_AUTHTOKEN` / `NGROK_DOMAIN`. Only one ngrok session per free account, so close other ngrok sessions.
- **The banner shows a `trycloudflare.com` URL:** ngrok wasn't used, and the line above the banner says why. Run `qurl <that url>` on your computer for this session, then fix the ngrok secrets for next time.
- **A brand-new Cloudflare fallback URL doesn't resolve:** wait a minute for DNS to propagate.
- **Claude Code: `Jinja Exception: System message must be at the beginning`**, or **`reasoning_effort "high" is not supported`:** the server is using the model's own template instead of [`templates/qwen3.8-27b.jinja`](templates/qwen3.8-27b.jinja). The script fetches it from this repo and prints a warning if that fails. Run all again.
- **Codex: `--profile colab cannot be used while ... config.toml contains legacy ... [profiles.colab]`:** re-run `setup.sh`. It moves the profile into `~/.codex/colab.config.toml`.
- **opencode doesn't list `colab/qwen3.8-27b`:** the config must use `provider` (singular) with `npm: @ai-sdk/openai-compatible`. Check that `COLAB_QWEN_URL`, `COLAB_QWEN_KEY` and `QWEN_CTX` are set in the shell that runs it (`qopencode` sets them).
- **Context size:** it depends on the GPU, and the shortcuts read it from the server (`/v1/models` → `n_ctx`, or `max_model_len` on a TPU) every time you start one. `qclaude` sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, `qcodex` sets `model_context_window` (and compacts at 80% of it), `qopencode` sets `QWEN_CTX` for opencode's `limit.context`, and `qpi` writes it into pi's model entry.
- **Several servers: `qcheck` lists only `public`:** Tailscale isn't running or logged in on your computer, the notebook has no `TAILSCALE_AUTHKEY` secret (the banner then has no `tailnet` line), or the key expired. The notebook prints why it couldn't join; its log is `logs/tailscale.log`.
- **`qwen: router did not start`:** the shortcut connected straight to one server instead. See `~/.config/colab-qwen/router.log`; another program on port 18091 can be avoided with `QWEN_ROUTER_PORT`.
- **Out of memory after changing settings:** lower `QWEN_CTX`. The script also steps the context down by itself if loading fails.

## Development
`pip install pytest jinja2 && pytest`: tests for the chat template, the script's pure functions and the router.

## Credits
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen team (Apache-2.0). `templates/qwen3.8-27b.jinja` is derived from its chat template.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [bartowski's GGUF quants](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF).
- [vllm-tpu / tpu-inference](https://github.com/vllm-project/tpu-inference); the TPU setup follows [ARahim3/kaggle-tpu-lab](https://github.com/ARahim3/kaggle-tpu-lab) (MIT).

## License
[MIT](LICENSE). The model and the chat template it's derived from are Apache-2.0 (Qwen).

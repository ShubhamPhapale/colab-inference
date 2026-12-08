"""
Qwen3.8-27B -> private OpenAI-compatible API (for opencode agentic coding) on free/cheap
notebook GPUs: Colab (T4 / L4 / A100), Kaggle (2x T4 / P100), or any Linux+NVIDIA box.
Also Kaggle's TPU VM v5e-8 (experimental): full bf16 weights served by vllm-tpu instead.

Hardware-aware: detects the GPUs, then picks the best quant + context that fit, the right
llama.cpp binary, and agentic-coding server settings. Safe to re-run after any restart.

Run in a notebook cell:  %run qwen_colab_server.py      (the repo's notebook does this)

Secrets (Colab: key icon "Secrets"; Kaggle: Add-ons -> Secrets; elsewhere: env vars):
  QWEN_API_KEY     your API key (openssl rand -hex 32)   - required for a stable key
  NGROK_AUTHTOKEN  ngrok authtoken                        - for a stable URL
  NGROK_DOMAIN     your free ngrok static domain          - for a stable URL
  TAILSCALE_AUTHKEY optional: join your Tailscale network as qwen-<platform>-<gpu>, so clients
                   can find and pick among several running servers (see README)
  HF_TOKEN         optional; on a TPU, a token with write access keeps the compiled TPU graphs in a
                   private Hugging Face repo, so later starts skip compiling (~20-40 min)
Overrides (env vars or edit below): QWEN_QUANT=IQ3_XS  QWEN_CTX=32768  QWEN_REASONING=medium
                                    QWEN_NAME=my-t4 (tailnet name: qwen-my-t4)
                                    QWEN_LOG_DIR=/content/drive/MyDrive/qwen-logs (keep logs off the VM)
                                    TPU: QWEN_VLLM_TPU=latest (newest release; its first start compiles)
                                         QWEN_XLA_CACHE_REPO=you/repo (default <HF user>/qwen-tpu-xla-cache)
"""

import glob, hashlib, json, os, re, secrets, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

T0 = time.time()

# ----------------------------- config --------------------------------------
HF_REPO     = "bartowski/Qwen3.8-27B-GGUF"
MODEL_ALIAS = "qwen3.8-27b"
QUANT       = os.environ.get("QWEN_QUANT", "auto")        # auto | e.g. IQ3_XS, Q4_K_M, Q6_K
CTX         = int(os.environ.get("QWEN_CTX", "0"))        # 0 = auto (largest sensible that fits)
REASONING   = os.environ.get("QWEN_REASONING", "medium")     # low|medium|xhigh (GPU; see templates/)
PORT        = 8091                                     # 8080 is taken by Colab itself
LLAMA_TAG   = "b12966"
# llama.cpp built by .github/workflows/llama-build.yml (release llama-<tag>-native) with native kernels for the
# T4 (sm_75), for which the official build only ships PTX: the driver would compile it at every start (~2-3 min).
# (The official build also has only PTX for P100 sm_60 and A100 sm_80; add them to the workflow if ever used. It
# has native code for A10 sm_86 and L4 sm_89.)
# It also keeps 2 copies for pipeline parallelism (fits next to the model on 2x T4; the default 4 doesn't).
PREBUILT    = "https://github.com/ShubhamPhapale/colab-inference/releases/download"
PREBUILT_CC = {"75"}
REPO_RAW    = "https://raw.githubusercontent.com/ShubhamPhapale/colab-inference/main"
TEMPLATE    = "templates/qwen3.8-27b.jinja"                # chat template both servers use
NAME        = os.environ.get("QWEN_NAME", "")               # tailnet name qwen-<NAME>; default <platform>-<gpu>
LOG_MAX_BYTES = 50 << 20     # a log past this size is rotated: <name>.log.1 .. .<LOG_KEEP>, oldest dropped
LOG_KEEP      = 3
STATUS_EVERY  = 300          # seconds between status lines in supervisor.log

# ----------------------------- GPU memory model ----------------------------
# Qwen3.8-27B architecture (config.json): 16 of 64 layers are full attention, 4 KV heads x 256 dim;
# the other 48 are linear attention with a fixed-size recurrent state per sequence.
KV_BYTES_PER_TOKEN = 16 * 2 * 4 * 256 * 34 / 32          # q8_0 K+V cache  ~= 34.8 KB/token
STATE_BYTES_PER_SEQ = 48 * 48 * 128 * 128 * 4            # recurrent state ~= 151 MB per slot
N_SLOTS = 2                                              # main agent + side requests (titles etc.)
# Calibrated on a Colab T4 (48k ctx, ubatch 1024, MTP): nvidia-smi total minus what's
# actually usable, plus CUDA context, compute buffers and the MTP draft context.
GPU_OVERHEAD = 0.95e9                                    # per GPU
SAFETY = 0.3e9                                           # headroom
# Multi-GPU: llama.cpp splits layers evenly, but the LAST GPU also holds the output layer and the
# MTP draft context's compute buffer (2860 MiB at ubatch 2048 on Kaggle 2x T4, measured), so it
# overflowed while GPU 0 had room. The layer split (-ts) gives the last GPU that much less.
LAST_GPU_EXTRA = 0.8e9                                   # output layer + cuBLAS workspace
MTP_DRAFT_PER_1K_UB = 1.45e9                             # MTP draft compute buffer per 1024 ubatch
# Best quality first. Never go below IQ3_XXS: tool-calling falls apart at 2-bit.
QUANT_LADDER = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "IQ3_M", "IQ3_XS", "IQ3_XXS"]
CTX_STEPS = [131072, 98304, 65536, 49152, 40960, 32768, 24576, 16384]
MIN_GOOD_CTX = 32768        # agentic coding (opencode's prompt + tools ~10k) needs at least this

# ----------------------------- TPU settings --------------------------------
# llama.cpp has no TPU backend, so TPUs serve the full bf16 weights (~55 GB) with vllm-tpu,
# 8-way tensor parallel. Recipe from github.com/ARahim3/kaggle-tpu-lab (MIT), without its MTP patch:
# stock vllm-tpu 0.28.0 corrupts output with MTP on this model, so MTP stays off here.
TPU_HF_REPO = "Qwen/Qwen3.8-27B"
# One tested release, so the compiled graphs kept in XLA_CACHE_REPO keep matching; a new release costs one
# 20-40 min compile. 0.29+ caches earlier turns (prefix caching) for hybrid linear-attention models like
# this one (tpu-inference #3422). No fallback to another version: 0.28.0 (the recipe's) died on its first
# request at 262k and at 131k context (2026-12-08), after compiling ~10 min each; a failed install is
# retried instead. QWEN_VLLM_TPU=latest takes the newest release on PyPI, or name a version.
VLLM_TPU_VERSION = os.environ.get("QWEN_VLLM_TPU", "0.34.0")
TPU_CTX     = CTX or 262144                 # native context; 8 x 16 GB HBM holds it
# Requests decoded together: one, with prefix caching on; vLLM queues the others. With prefix caching
# on, vllm-tpu mixes up this hybrid model's requests that run together: most stopped after 1-3 tokens
# or came back garbled (0.34.0, 2 at once: 2 of 6 correct, 4 at once: 3 of 12, one at a time: 6 of 6;
# tested 2026-12-06; tpu-inference #3735, open: same model, clean with prefix caching off).
# QWEN_TPU_SEQS=4 runs 4 at once with prefix caching off instead (every turn re-reads the
# conversation, ~5 s per 50k tokens); start-up then checks that answers given together are right,
# and falls back to one at a time if not.
TPU_SEQS    = max(1, int(os.environ.get("QWEN_TPU_SEQS", "1")))
# Kaggle: attach a copy of the weights (Add Input > Models, e.g. dangkhoa2016/qwen-qwen3-8-27b, a mirror
# whose 18 safetensors are byte-identical to Hugging Face's) and they are read from there instead of
# downloaded (34 min at 27 MB/s on 2026-12-08). Each file is checked against Hugging Face's SHA-256 first;
# one that differs is downloaded instead. QWEN_VERIFY_WEIGHTS=0 skips the check.
VERIFY_WEIGHTS = os.environ.get("QWEN_VERIFY_WEIGHTS", "1") != "0"
# Compiling the TPU graphs is most of a first start (~20-40 min). vLLM keeps them in JAX's compilation
# cache, but that is on the VM's disk, gone with the session. With an HF_TOKEN that can write, they are
# also kept in this private Hugging Face repo (one folder per vllm-tpu version) and loaded at the next
# start, so only the first start of a vllm-tpu version compiles.
XLA_CACHE_REPO = os.environ.get("QWEN_XLA_CACHE_REPO", "")   # default: <your HF user>/qwen-tpu-xla-cache


# ----------------------------- platform, secrets, helpers ------------------
# Kaggle first: its image is built on Colab's, so it also has /content and COLAB_RELEASE_TAG.
PLATFORM = ("kaggle" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or "KAGGLE_URL_BASE" in os.environ
            or Path("/kaggle/working").is_dir() else
            "colab" if "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists() else "linux")


def _kaggle_secret(name):
    from kaggle_secrets import UserSecretsClient
    return UserSecretsClient().get_secret(name)


def _colab_secret(name):
    from google.colab import userdata
    return userdata.get(name)


_SECRETS = {}


def secret(name):
    """Env var, else the notebook's secret store (Kaggle's on Kaggle, else Colab's)."""
    if os.environ.get(name):
        return os.environ[name]
    if name not in _SECRETS:
        # Never ask Colab's store on Kaggle: off Colab its request can wait forever for a reply.
        order = [_kaggle_secret] if PLATFORM == "kaggle" else [_colab_secret, _kaggle_secret]
        val = None
        for get in order:
            try:
                val = get(name)
            except Exception:
                continue
            if val:
                break
        _SECRETS[name] = (val or "").strip() or None
    return _SECRETS[name]


def sh(cmd, **kw):
    log("+ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def fetch(url, dest):
    tmp = Path(str(dest) + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)      # e.g. bin/, which only the GPU path made
    sh(["curl", "-fL", "--retry", "5", "-sS", "-o", str(tmp), url])
    tmp.rename(dest)


def pick_root():
    """Largest-free-space writable dir (Kaggle's /kaggle/working is capped at 20 GB)."""
    cands = [p for p in ("/content", "/kaggle/tmp", "/tmp", str(Path.home())) if Path(p).is_dir()]
    best = max(cands, key=lambda p: shutil.disk_usage(p).free)
    return Path(best) / "llm"


ROOT = pick_root()


# ----------------------------- logs ----------------------------------------
# Everything lands in LOG_DIR, one file per process, every line stamped with UTC wall-clock time:
#   supervisor.log    this script: each step, restart and failed check, plus a status line every 5 min
#   llama-server.log  (vllm.log on a TPU) the model server: one block per request (slot, prompt
#                     progress, speed); llama-server's own timestamps count from its start, so lines
#                     are stamped here as they arrive
#   tunnel.log        ngrok or cloudflared, one line per connection
#   tailscale.log     tailscaled, verbose
# The VM's disk is gone when the runtime ends; point QWEN_LOG_DIR at a mounted Google Drive folder
# to keep the logs (README: Logs).

LOG_DIR = Path(os.environ.get("QWEN_LOG_DIR") or ROOT / "logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def now():
    """UTC wall-clock time with milliseconds, e.g. 2026-12-04T13:11:26.123Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def log(msg, show=True):
    """Append to supervisor.log, timestamped, and print it in the notebook unless show is False."""
    line = f"{now()} {msg}"
    if show:
        print(line, flush=True)
    with open(LOG_DIR / "supervisor.log", "a") as f:
        f.write(line + "\n")


def popen_stamped(cmd, path, **kw):
    """Start cmd with its output appended to path, each line prefixed with now(). A thread copies
    the lines across; the child runs in its own session, like the other servers here.
    restore_signals=False keeps SIGPIPE ignored in the child, as it is in Python: if the notebook
    kernel restarts, the copying thread is gone, and the server keeps serving with its log writes
    failing instead of being killed by its next log line."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                            restore_signals=False, **kw)

    def copy(out):
        with out:
            for line in proc.stdout:
                out.write(now().encode() + b" " + line)
                out.flush()

    threading.Thread(target=copy, args=(open(path, "ab"),), daemon=True).start()
    return proc


def rotate(path, max_bytes=LOG_MAX_BYTES, keep=LOG_KEEP):
    """Rotate path once it passes max_bytes, while its writer keeps it open: copy it to path.1
    (older copies move up to path.<keep>, the oldest is dropped), then truncate it in place. Every
    writer here opens its log in append mode, so it carries on at the new end of the file."""
    if not path.exists() or path.stat().st_size < max_bytes:
        return False
    for i in range(keep - 1, 0, -1):
        older = path.with_name(f"{path.name}.{i}")
        if older.exists():
            older.replace(path.with_name(f"{path.name}.{i + 1}"))
    shutil.copyfile(path, path.with_name(f"{path.name}.1"))
    with open(path, "r+b") as f:
        f.truncate()
    return True


API_KEY = secret("QWEN_API_KEY")
if not API_KEY:
    API_KEY = "sk-" + secrets.token_urlsafe(24)
    log("!! No QWEN_API_KEY secret - generated a temporary key (changes on every restart).")


def chat_template():
    """The repo's Qwen3.8 chat template (its header lists what differs from Qwen's): next to this
    script in a clone, else fetched from the repo the same way the notebook fetches the script."""
    here = Path(__file__).resolve().parent / TEMPLATE
    if here.exists():
        return here
    out = ROOT / "chat_template.jinja"
    try:
        fetch(f"{REPO_RAW}/{TEMPLATE}", out)
        return out
    except subprocess.CalledProcessError:
        log("!! could not fetch the chat template; using the model's own (Claude Code may fail with"
            " 'System message must be at the beginning', and only low/medium/xhigh effort work)")
        return None


def install_tunnel_bin(kind):
    if kind == "ngrok" and not shutil.which("ngrok") and not (ROOT / "bin/ngrok").exists():
        fetch("https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz", ROOT / "bin/ngrok.tgz")
        with tarfile.open(ROOT / "bin/ngrok.tgz") as t:
            t.extractall(ROOT / "bin", filter="data")
    if kind == "cloudflared" and not (ROOT / "bin/cloudflared").exists():
        fetch("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
              ROOT / "bin/cloudflared")
        os.chmod(ROOT / "bin/cloudflared", 0o755)


# ----------------------------- GPU: plan -----------------------------------

def gpus():
    if not shutil.which("nvidia-smi"):
        sys.exit("!! No NVIDIA GPU or TPU found.\n"
                 "   Colab: Runtime > Change runtime type > T4 GPU.  Kaggle: Accelerator > GPU T4 x2 or TPU VM v5e-8.")
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    res = []
    for line in out.strip().splitlines():
        name, mem, cc = [x.strip() for x in line.split(",")]
        res.append(dict(name=name, vram=int(mem) * 2**20, cc=cc.replace(".", "")))
    return res


def quant_sizes():
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{HF_REPO}/tree/main", timeout=30) as r:
        files = json.load(r)
    sizes = {}
    for f in files:
        m = re.fullmatch(r"Qwen3\.8-27B-(.+)\.gguf", f["path"])
        if m and not f["path"].startswith("mmproj"):
            sizes[m.group(1)] = f.get("size", 0)
    return sizes


def need(size, ctx):
    return size + ctx * KV_BYTES_PER_TOKEN + N_SLOTS * STATE_BYTES_PER_SEQ


def plan(g):
    budget = sum(x["vram"] for x in g) - GPU_OVERHEAD * len(g) - SAFETY
    sizes = quant_sizes()
    ladder = [q for q in QUANT_LADDER if q in sizes]
    # Decode speed ~ memory bandwidth / model size. On slow GPUs (T4 320 GB/s, P100) a bigger
    # quant costs a lot of speed for a little quality, so cap it; fast GPUs (L4+, A100) go higher.
    cc = min(int(x["cc"]) for x in g)
    cap = "Q4_K_M" if cc < 80 or cc == 89 and len(g) == 1 and budget < 30e9 else "Q8_0"
    ladder = ladder[ladder.index(cap):] if cap in ladder else ladder
    if QUANT != "auto":
        ladder = [QUANT]
    # 1) best quant that still allows a comfortable 64k, else 32k context
    for want in (65536, 49152, MIN_GOOD_CTX, CTX_STEPS[-1]):
        q = next((q for q in ladder if need(sizes[q], CTX or want) <= budget), None)
        if q:
            break
    if not q:
        q = ladder[-1]
    # 2) then the largest context that fits with it
    ctx = CTX or next((c for c in CTX_STEPS if need(sizes[q], c) <= budget), CTX_STEPS[-1])
    return dict(quant=q, file=f"Qwen3.8-27B-{q}.gguf", size=sizes[q], ctx=ctx, budget=budget)


def tensor_split(g, mtp, ub):
    """-ts weights for multi-GPU: each GPU's usable memory, minus the last GPU's extra load."""
    if len(g) < 2:
        return None
    extra = LAST_GPU_EXTRA + (MTP_DRAFT_PER_1K_UB * ub / 1024 if mtp else 0)
    w = [x["vram"] - GPU_OVERHEAD - (extra if i == len(g) - 1 else 0) for i, x in enumerate(g)]
    return ",".join(f"{max(v, 1e9) / 1e9:.1f}" for v in w)


# ----------------------------- GPU: install and launch ---------------------

NATIVE = False                                    # llama-server has native kernels for this GPU


def install_llama(cc):
    """llama-server for this GPU, and its LD_LIBRARY_PATH. First the build made for it (PREBUILT_CC), then
    the official CUDA build: that one ships PTX for sm_50..sm_90, which the NVIDIA driver compiles for GPUs
    without native code (e.g. T4 sm_75) on first use, ~2-3 min every new runtime. Last, a source build."""
    global NATIVE
    official = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
    cudart = f"{official}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"   # CUDA 12.8 runtime libs
    builds = []
    if cc in PREBUILT_CC:
        builds.append((f"{LLAMA_TAG}-native", [
            f"{PREBUILT}/llama-{LLAMA_TAG}-native/llama-{LLAMA_TAG}-native-linux-x64.tar.gz", cudart]))
    builds.append((LLAMA_TAG, [f"{official}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", cudart]))
    for name, urls in builds:
        bin_dir = ROOT / "bin" / name
        server = bin_dir / "llama-server"
        ld = (f"{bin_dir}:/usr/lib64-nvidia:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:"
              "/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""))
        try:
            if not server.exists():
                bin_dir.mkdir(parents=True, exist_ok=True)
                tgz = ROOT / "bin" / "dl.tar.gz"
                for url in urls:
                    fetch(url, tgz)
                    with tarfile.open(tgz) as t:
                        for m in t.getmembers():               # flatten into bin_dir
                            if m.isfile() or m.issym():
                                m.name = Path(m.name).name
                                t.extract(m, bin_dir, filter="data")
                    tgz.unlink()
            if sees_gpu(server, ld):
                NATIVE = name != LLAMA_TAG
                if NATIVE:
                    log(f">> llama.cpp {LLAMA_TAG} with native kernels for sm_{cc}: nothing to compile at start")
                return server, ld
            log(f"!! llama.cpp build {name} can't see this GPU (sm_{cc})")
        except Exception as e:
            log(f"!! llama.cpp build {name} not available ({e})"
                + ("; using the official build (the driver compiles its kernels on first use: ~2-3 min)"
                   if name != LLAMA_TAG else ""))
        shutil.rmtree(bin_dir, ignore_errors=True)          # never keep half a build
    bin_dir = ROOT / "bin" / LLAMA_TAG
    server = bin_dir / "llama-server"
    ld = f"{bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")
    bin_dir.mkdir(parents=True, exist_ok=True)
    log(f">> building llama.cpp from source for sm_{cc} (slow: ~1h on 2 vCPUs)")
    src = ROOT / "src"
    if not src.exists():
        sh(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG,
            "https://github.com/ggml-org/llama.cpp", str(src)])
    sh(["cmake", "-S", str(src), "-B", str(src / "build"), "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cc}",
        "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DGGML_NATIVE=OFF",
        "-DBUILD_SHARED_LIBS=OFF", "-DGGML_SCHED_MAX_COPIES=2", "-DCMAKE_BUILD_TYPE=Release"],
       stdout=subprocess.DEVNULL)
    sh(["cmake", "--build", str(src / "build"), f"-j{os.cpu_count() + 1}", "--target", "llama-server"],
       stdout=subprocess.DEVNULL)
    shutil.copy2(src / "build/bin/llama-server", server)
    NATIVE = True
    return server, ld


def sees_gpu(server, ld):
    out = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True,
                         env=dict(os.environ, LD_LIBRARY_PATH=ld)).stdout
    return "CUDA" in out


def hf_cli():
    """The `hf` command, installed into the notebook's Python (with uv) if it is missing."""
    if not shutil.which("hf"):
        sh(f"{sys.executable} -m pip install -q uv 'huggingface_hub[hf_xet]'")
    return shutil.which("hf") or str(Path(sys.executable).parent / "hf")


def hf_env():
    env = dict(os.environ, HF_XET_HIGH_PERFORMANCE="1")   # more parallel connections
    if secret("HF_TOKEN"):
        env["HF_TOKEN"] = secret("HF_TOKEN")
    return env


def install_model(p):
    path = ROOT / "models" / p["file"]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for old in path.parent.glob("*.gguf"):          # switched quant: free the disk
        old.unlink()
    hf = hf_cli()                                   # the download is the biggest part of a start
    t0 = time.time()
    sh([hf, "download", HF_REPO, "--include", p["file"], "--local-dir", str(path.parent)], env=hf_env())
    secs = time.time() - t0
    log(f">> model downloaded in {secs:.0f} s ({p['size'] / max(secs, 1) / 1e6:.0f} MB/s)")
    return path


def direct_read(model, meminfo="/proc/meminfo"):
    """Read the model straight from disk (llama.cpp --load-mode dio) when RAM can't keep it cached, e.g. a Colab
    T4 (12.7 GB RAM, 12.8 GB model): memory-mapping it then pages it in piece by piece, about half the disk's
    speed (101 s vs 54 s measured). With room to spare (Kaggle, 29 GB), the file is still in RAM from the
    download and memory-mapping is faster. LLAMA_ARG_LOAD_MODE set by hand wins."""
    if os.environ.get("LLAMA_ARG_LOAD_MODE"):
        return False
    try:
        total = next(int(l.split()[1]) * 1024 for l in open(meminfo) if l.startswith("MemTotal:"))
        return total < Path(model).stat().st_size + (4 << 30)       # + llama-server's host RAM (prompt cache)
    except (OSError, StopIteration, ValueError):
        return False


def server_cmd(server, model, ctx, mtp, ubatch, tmpl=None, ts=None, dio=False):
    cmd = [str(server), "-m", str(model), "--alias", MODEL_ALIAS,
           "--host", "127.0.0.1", "--port", str(PORT), "--api-key", API_KEY,
           "-ngl", "all", "-fa", "on",
           "-c", str(ctx), "-np", str(N_SLOTS), "-kvu",     # slots share one KV pool: side requests
           "-ctk", "q8_0", "-ctv", "q8_0",                  # don't evict the agent's prompt cache
           "-ub", str(ubatch), "-b", str(4 * ubatch if ts else max(2048, ubatch)),
                                                            # multi-GPU (ts): 4 ubatches a batch, so GPU 0
                                                            # reads the next while GPU 1 finishes one
           "--cache-ram", "4096",                           # host-RAM prompt cache
           "--jinja", "--reasoning-effort", REASONING,
           "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
           "--no-ui", "--no-mmproj",                        # API only: no web chat page on the public URL
           "--log-prefix", "--log-colors", "off"]           # I/W/E level on each line, no colour codes
    if mtp:
        cmd += ["--spec-type", "draft-mtp"]
    if ts:
        cmd += ["-ts", ts]
    if tmpl:
        cmd += ["--chat-template-file", str(tmpl)]
    if dio:
        cmd += ["--load-mode", "dio"]
    return cmd


# ----------------------------- TPU -----------------------------------------

def latest_vllm_tpu():
    try:
        with urllib.request.urlopen("https://pypi.org/pypi/vllm-tpu/json", timeout=20) as r:
            v = json.load(r)["info"]["version"]          # newest non-pre-release
        if re.fullmatch(r"\d+(\.\d+)+", v):
            return v
    except Exception as e:
        log(f"!! could not look up the latest vllm-tpu ({e})")
    return None


def tpu_py(ver):
    return ROOT / f"venv-tpu-{ver}" / "bin" / "python"


def has_tpu():
    return bool(glob.glob("/dev/accel*") or glob.glob("/dev/vfio/[0-9]*")
                or any(k in os.environ for k in ("TPU_ACCELERATOR_TYPE", "TPU_NAME", "TPU_WORKER_ID")))


def xla_dir(ver):
    return ROOT / "xla_cache" / ver


def tpu_env(ver=None):
    # More compile threads than vLLM's 1: the host has plenty of CPUs, and a first start is mostly compiling.
    workers = max(4, min(8, (os.cpu_count() or 32) // 8))
    env = dict(os.environ, MIN_TOKEN_BUCKET="64", NUM_PRECOMPILE_WORKERS=str(workers), HF_HOME=str(ROOT / "hf"))
    if ver:
        env["VLLM_XLA_CACHE_PATH"] = str(xla_dir(ver))     # restarts (and, with XLA_CACHE_REPO, sessions) skip compiling
    env.pop("TPU_LIBRARY_PATH", None)        # the venv ships its own libtpu
    return env


def install_vllm_tpu(ver, tries=3):
    """vllm-tpu==ver in its own venv (kept across re-runs). Returns its python, or None if it failed."""
    py = tpu_py(ver)
    ok = [str(py), "-c", "import importlib.util as u; "
          "assert u.find_spec('vllm') and u.find_spec('tpu_inference')"]
    if py.exists() and subprocess.run(ok, capture_output=True).returncode == 0:
        return py
    venv = py.parent.parent
    # A weight download running alongside can starve uv: at its default 30 s timeout one wheel timed out and
    # the whole install failed (2026-12-08). Longer timeout, more retries, and whole-install retries, which
    # reuse what is already downloaded. The cache sits on the venv's disk, so uv hard-links instead of copying.
    env = dict(os.environ, UV_HTTP_TIMEOUT="300", UV_HTTP_RETRIES="8", UV_CACHE_DIR=str(ROOT / "uv-cache"))
    for i in range(1, tries + 1):
        shutil.rmtree(venv, ignore_errors=True)
        try:
            sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
            sh([sys.executable, "-m", "uv", "venv", str(venv), "--python", sys.executable, "-q"], env=env)
            # CPU torch: the default PyPI torch pulls ~3 GB of CUDA libraries a TPU never uses.
            sh([sys.executable, "-m", "uv", "pip", "install", "--python", str(py),
                "--torch-backend=cpu", f"vllm-tpu=={ver}"], env=env)
            subprocess.run(ok, check=True)
            return py
        except subprocess.CalledProcessError as e:
            log(f"!! installing vllm-tpu {ver} failed, try {i} of {tries} ({e})")
    return None


def tpu_devices(py):
    code = ("import jax; d = jax.devices(); "
            "print('TPU_CHECK', len(d), d[0].platform, '|', getattr(d[0], 'device_kind', ''))")
    r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, env=tpu_env(), timeout=300)
    m = re.search(r"TPU_CHECK (\d+) (\S+) \| (.*)", r.stdout)
    restart = ("   Kaggle sometimes starts a TPU session without a TPU attached: stop the session and"
               " start it again." if PLATFORM == "kaggle" else "")
    if not m:
        sys.exit("!! jax could not open the TPU:\n" + (r.stdout + r.stderr)[-1500:] + "\n" + restart)
    n, plat, kind = int(m[1]), m[2], m[3].strip()
    if plat != "tpu" or n < 8:
        sys.exit(f"!! jax sees {n} {plat} device(s) {kind}. Qwen3.8-27B in bf16 needs 8 TPU chips "
                 "(Kaggle: TPU VM v5e-8).\n" + restart)
    if re.search(r"\bv[23]\b", kind):
        sys.exit(f"!! {kind}: vllm-tpu supports TPU v5e / v6e / v7x only.")
    return n, kind


def hf_repo_files(repo):
    """{path: entry} for the repo's files, from Hugging Face's API; LFS entries carry the SHA-256."""
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/main", headers=(
        {"Authorization": f"Bearer {secret('HF_TOKEN')}"} if secret("HF_TOKEN") else {}))
    with urllib.request.urlopen(req, timeout=30) as r:
        return {f["path"]: f for f in json.load(r) if f.get("type") == "file"}


def attached_weights(want):
    """A folder under /kaggle/input (a Kaggle model or dataset) holding every safetensors file in `want`
    at its exact size, or None."""
    for idx in sorted(glob.glob("/kaggle/input/**/model.safetensors.index.json", recursive=True)):
        d = Path(idx).parent
        if all((d / n).is_file() and (d / n).stat().st_size == f["size"] for n, f in want.items()):
            return d
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def install_tpu_weights():
    dest = ROOT / "models" / "Qwen3.8-27B"
    try:
        want = {n: f for n, f in hf_repo_files(TPU_HF_REPO).items() if n.endswith(".safetensors")}
    except Exception as e:
        log(f"!! could not list {TPU_HF_REPO} on Hugging Face ({e}); attached weights are not used")
        want = {}
    src = want and attached_weights(want)
    if src:
        dest.mkdir(parents=True, exist_ok=True)
        bad = []
        if VERIFY_WEIGHTS:
            t0 = time.time()
            log(f">> using the attached weights in {src}: checking their SHA-256 against Hugging Face's")
            with ThreadPoolExecutor(max_workers=8) as pool:
                sums = dict(zip(want, pool.map(lambda n: sha256(src / n), want)))
            bad = [n for n, f in want.items() if sums[n] != (f.get("lfs") or {}).get("oid")]
            log(f"   checked {len(want)} files in {time.time() - t0:.0f} s: "
                + (f"{len(bad)} differ ({', '.join(bad)}), downloading those instead" if bad else "all match"))
        else:
            log(f">> using the attached weights in {src} (not checked: QWEN_VERIFY_WEIGHTS=0)")
        for n in want:                              # the model folder: links to the attached files
            link = dest / n
            if link.is_symlink() or link.exists():
                link.unlink()
            if n not in bad:
                link.symlink_to(src / n)
        # config, tokenizer, index from Hugging Face (small, and current), plus any file that differed
        sh([hf_cli(), "download", TPU_HF_REPO, "--exclude", "*.safetensors", "--local-dir", str(dest)], env=hf_env())
        if bad:
            sh([hf_cli(), "download", TPU_HF_REPO, *bad, "--local-dir", str(dest)], env=hf_env())
        return dest
    if PLATFORM == "kaggle":
        log("   tip: attach the weights as a Kaggle input (Add Input > Models: dangkhoa2016/qwen-qwen3-8-27b)"
            " to skip this ~55 GB download")
    for link in dest.glob("*.safetensors") if dest.exists() else []:
        if link.is_symlink():                       # from an earlier run with attached weights
            link.unlink()
    have = sum(f.stat().st_size for f in dest.glob("*.safetensors")) if dest.exists() else 0
    if shutil.disk_usage(ROOT).free + have < 60e9:
        sys.exit(f"!! {ROOT} has {shutil.disk_usage(ROOT).free / 1e9:.0f} GB free; the bf16 weights need ~56 GB.")
    t0 = time.time()
    sh([hf_cli(), "download", TPU_HF_REPO, "--local-dir", str(dest)], env=hf_env())   # resumes; skips finished files
    got = sum(f.stat().st_size for f in dest.glob("*.safetensors")) - have
    log(f">> weights downloaded in {time.time() - t0:.0f} s ({got / max(time.time() - t0, 1) / 1e6:.0f} MB/s)")
    return dest


# The compiled TPU graphs, kept between sessions in a private Hugging Face repo (see XLA_CACHE_REPO).
# Small scripts run in the notebook's Python, whose huggingface_hub hf_cli() made recent.
XLA_FETCH = r"""
import sys
from huggingface_hub import HfApi, snapshot_download
repo, ver, dest = sys.argv[1:4]
repo = repo or HfApi().whoami()["name"] + "/qwen-tpu-xla-cache"
print("REPO", repo, flush=True)
try:
    snapshot_download(repo, allow_patterns=[ver + "/*"], local_dir=dest)
except Exception as e:
    if type(e).__name__ != "RepositoryNotFoundError":      # none yet: the first upload creates it
        raise
"""
XLA_SAVE = r"""
import sys
from huggingface_hub import HfApi
repo, ver, folder = sys.argv[1:4]
names = sys.stdin.read().split()
api = HfApi()
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=folder, path_in_repo=ver, allow_patterns=names,
                  commit_message=f"vllm-tpu {ver}: {len(names)} compiled graphs")
"""
XLA = {}                                    # vllm-tpu version -> (repo, names already in the repo)
XLA_FETCHED = {}                            # vllm-tpu version -> graphs fetched at start


def xla_files(ver):
    d = xla_dir(ver)
    return {f.relative_to(d).as_posix(): f for f in d.rglob("*")
            if f.is_file() and not f.name.endswith("-atime")}    # -atime: JAX's last-use stamps


def fetch_xla_cache(ver):
    """Download the compiled graphs earlier sessions kept for this vllm-tpu version. Returns True if any."""
    if ver in XLA:
        return XLA_FETCHED.get(ver, 0) > 0
    if not secret("HF_TOKEN"):
        log("   no HF_TOKEN: compiled TPU graphs are not kept between sessions, so every start compiles"
            " (~20-40 min). An HF_TOKEN with write access makes later starts skip it.")
        XLA[ver] = (None, set())
        return False
    t0 = time.time()
    xla_dir(ver).mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-c", XLA_FETCH, XLA_CACHE_REPO, ver, str(ROOT / "xla_cache")],
                       capture_output=True, text=True, env=hf_env(), timeout=1800)
    m = re.search(r"^REPO (\S+)", r.stdout, re.M)
    if r.returncode or not m:
        log(f"!! could not fetch compiled TPU graphs: {(r.stderr or r.stdout).strip()[-300:]}")
        XLA[ver] = (m and m[1], set(xla_files(ver)))  # keep what did arrive
        if m:                                        # the repo is known: still save what this start compiles
            threading.Thread(target=keep_xla_cache, args=(ver,), daemon=True).start()
        return False
    have = xla_files(ver)
    XLA[ver] = (m[1], set(have))
    XLA_FETCHED[ver] = len(have)
    if have:
        size = sum(f.stat().st_size for f in have.values())
        log(f">> {len(have)} compiled TPU graphs for vllm-tpu {ver} ({size / 1e9:.1f} GB) from hf.co/{m[1]}"
            f" in {time.time() - t0:.0f} s")
    else:
        log(f"   no compiled TPU graphs for vllm-tpu {ver} in hf.co/{m[1]} yet: this start compiles them"
            " (~20-40 min) and saves them there as they finish")
    threading.Thread(target=keep_xla_cache, args=(ver,), daemon=True).start()
    return bool(have)


def keep_xla_cache(ver):
    """Every 5 min, upload graphs compiled since (written 2+ min ago, so finished): during a first start's
    precompile, and later shapes compiled on first use. A session that dies midway keeps what it saved."""
    repo, have = XLA[ver]
    fails = 0
    while fails < 3:
        time.sleep(300)
        files = xla_files(ver)
        new = sorted(n for n, f in files.items() if n not in have and time.time() - f.stat().st_mtime > 120)
        if not new:
            continue
        t0, size = time.time(), sum(files[n].stat().st_size for n in new)
        r = subprocess.run([sys.executable, "-c", XLA_SAVE, repo, ver, str(xla_dir(ver))], input="\n".join(new),
                           capture_output=True, text=True, env=hf_env(), timeout=3600)
        if r.returncode == 0:
            have.update(new)
            log(f">> saved {len(new)} compiled TPU graphs ({size / 1e9:.2f} GB) to hf.co/{repo}"
                f" in {time.time() - t0:.0f} s", show=False)
        else:
            fails += 1
            log(f"!! could not save compiled TPU graphs to hf.co/{repo} (does HF_TOKEN have write access?):"
                f" {r.stderr.strip()[-300:]}")


def prefix_caching_ok(ver):
    """0.29+ caches earlier turns for this hybrid model (tpu-inference #3422); 0.28 has it off."""
    return tuple(int(x) for x in re.findall(r"\d+", ver)[:2]) >= (0, 29)


def tpu_server_cmd(ver, model, ctx, tmpl, seqs=TPU_SEQS):
    cmd = [str(tpu_py(ver)), "-m", "vllm.entrypoints.openai.api_server", "--model", str(model),
           "--served-model-name", MODEL_ALIAS, "--host", "127.0.0.1", "--port", str(PORT),
           "--api-key", API_KEY, "--tensor-parallel-size", "8",
           "--max-model-len", str(ctx), "--max-num-seqs", str(seqs),
           "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
           "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})]   # text only: ~10 min less compiling
    if seqs == 1 and prefix_caching_ok(ver):   # reuse earlier turns' prompt
        cmd += ["--enable-prefix-caching"]
    else:                                   # it mixes up requests run together (see TPU_SEQS)
        cmd += ["--no-enable-prefix-caching"]
    if tmpl:
        cmd += ["--chat-template", str(tmpl)]
    return cmd


# ----------------------------- tailnet (optional) ---------------------------
# With a TAILSCALE_AUTHKEY secret the server also joins your Tailscale network as qwen-<name>.
# Clients then list every running server and pick the best one when they start (README: several
# servers). Userspace mode needs no root or TUN device: tailscaled forwards incoming tailnet
# connections to 127.0.0.1:<port>. State lives in memory, so the node is ephemeral and Tailscale
# removes it soon after the notebook stops.

def node_name(hardware):
    """qwen-<platform>-<hardware>, e.g. qwen-colab-t4, qwen-kaggle-2xt4, qwen-kaggle-tpu."""
    name = NAME or f"{PLATFORM}-{hardware}"
    return "qwen-" + re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")


def gpu_label(g):
    model = (re.findall(r"[A-Z]+\d+[A-Z]*", g[0]["name"]) or ["gpu"])[0].lower()   # "Tesla T4" -> t4
    return model if len(g) == 1 else f"{len(g)}x{model}"


def install_tailscale():
    d = ROOT / "bin/tailscale"
    if not (d / "tailscaled").exists():
        with urllib.request.urlopen("https://pkgs.tailscale.com/stable/?mode=json", timeout=30) as r:
            tarball = json.load(r)["Tarballs"]["amd64"]
        fetch(f"https://pkgs.tailscale.com/stable/{tarball}", ROOT / "bin/tailscale.tgz")
        with tarfile.open(ROOT / "bin/tailscale.tgz") as t:
            t.extractall(ROOT / "bin", filter="data")
        (ROOT / "bin" / tarball.removesuffix(".tgz")).rename(d)
    return d


def start_tailnet(name):
    """Join the tailnet as `name`. Returns (tailscaled process, http://<tailnet ip>:<port>), or
    (None, None) when there is no TAILSCALE_AUTHKEY secret or joining fails."""
    key = secret("TAILSCALE_AUTHKEY")
    if not key:
        return None, None
    if PLATFORM == "kaggle":
        # Kaggle stops the session within ~20 s of tailscaled starting, even before it logs in
        # (tested 2026-12-05). Kaggle servers use the ngrok URL instead, which tailnet servers leave free.
        log(">> Kaggle: no Tailscale (Kaggle stops sessions that run it); serving on the ngrok URL")
        return None, None
    try:
        d = install_tailscale()
    except Exception as e:                           # the server is already up: don't lose it over this
        log(f"!! could not install Tailscale ({e}); public URL only.")
        return None, None
    sock, ts_log = ROOT / "tailscaled.sock", LOG_DIR / "tailscale.log"
    keyfile = ROOT / "tailscale.key"                 # passed as file: so it never shows in `ps`
    keyfile.write_text(key); keyfile.chmod(0o600)
    log(f">> tailscaled  (log: {ts_log})")
    proc = subprocess.Popen([d / "tailscaled", "--tun=userspace-networking", "--state=mem:",
                             f"--statedir={ROOT / 'tailscale'}", f"--socket={sock}",
                             "--verbose=1"],                # connection-level detail, for debugging drops
                            stdout=open(ts_log, "ab"), stderr=subprocess.STDOUT, start_new_session=True)
    cli = [d / "tailscale", f"--socket={sock}"]
    try:
        subprocess.run(cli + ["up", f"--auth-key=file:{keyfile}", f"--hostname={name}", "--timeout=90s"],
                       check=True, capture_output=True, text=True, timeout=120)
        ip = subprocess.run(cli + ["ip", "-4"], check=True, capture_output=True, text=True).stdout.split()[0]
        return proc, f"http://{ip}:{PORT}"
    except (subprocess.SubprocessError, IndexError) as e:
        log(f"!! could not join the tailnet ({getattr(e, 'stderr', '') or e}); public URL only."
            f" Log: {ts_log}")
        stop(proc)
        return None, None
    finally:
        keyfile.unlink(missing_ok=True)


# ----------------------------- supervisor ----------------------------------

def wait_healthy(proc, timeout=900):
    t0 = last = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        if time.time() - last >= 300:
            last = time.time()
            log(f"   ... still starting ({int(last - t0) // 60} min)")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


SPEED = None                                      # measured by the first successful self-test


def speed_text(data, secs):
    t = data.get("timings") or {}                 # llama-server: prompt and generation speed separately
    if t.get("predicted_per_second"):
        s = f"prompt {t.get('prompt_per_second', 0):.0f} tok/s, generation {t['predicted_per_second']:.1f} tok/s"
        if t.get("draft_n"):
            s += f" (MTP accepted {t.get('draft_n_accepted', 0)} of {t['draft_n']} drafted tokens)"
        return s
    u = data.get("usage") or {}                   # vLLM: totals only
    if u.get("completion_tokens"):
        return f"{u.get('prompt_tokens', 0)} prompt + {u['completion_tokens']} generated tokens in {secs:.1f} s"
    return None


def self_test(proc, timeout=600):
    """Real ~1.5k-token requests before READY. Some allocations (e.g. cuBLAS workspaces) only happen on
    the first request, and a config that dies there should count as a failed load. With the official
    build that first request also compiles kernels (~2 min on a T4), so a second one, with a different
    prompt the cache can't skip, gives the READY speed; a native build needs only one."""
    global SPEED
    for word in ("lorem",) if NATIVE else ("lorem", "ipsum"):
        body = json.dumps({"model": MODEL_ALIAS, "max_tokens": 128, "messages": [
            {"role": "user", "content": f"{word} " * 1400 + "\nSummarize the text above in a few lines."}]}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={
            "Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
        except Exception as e:
            log(f"!! self-test request failed: {e}")
            return False
        if proc.poll() is not None:
            return False
    SPEED = SPEED or speed_text(data, time.time() - t0)
    time.sleep(2)
    return proc.poll() is None


def parallel_ok(n, rounds=3):
    """n different requests at once, 3 times: each must come back exactly right. Catches a server that
    mixes up requests decoded in one batch (see TPU_SEQS)."""
    def one(i, out):
        word = f"marker{secrets.token_hex(3)}"
        body = json.dumps({"model": MODEL_ALIAS, "max_tokens": 400, "temperature": 0,
                           "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user",
                           "content": f"{secrets.token_hex(40)}\nFirst write the word {word}. Then count from 1"
                                      " to 60, one number per line, nothing else."}]}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={
            "Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                text = json.load(r)["choices"][0]["message"]["content"] or ""
        except Exception as e:
            out[i] = f"failed ({e})"
            return
        nums = [l.strip() for l in text.splitlines() if l.strip().isdigit()]
        out[i] = None if word in text and nums == [str(k) for k in range(1, 61)] else repr(text[:80])
    for _ in range(rounds):
        out = {}
        ts = [threading.Thread(target=one, args=(i, out)) for i in range(n)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        bad = {i: v for i, v in out.items() if v}
        if bad:
            log(f"!! {len(bad)} of {n} requests answered together came back wrong, e.g. {next(iter(bad.values()))}")
            return False
    return True


def up(proc, timeout):
    """True once the server answers /health and passes the self-test. proc is None when start()
    could not launch anything (e.g. a vllm-tpu version failed to install)."""
    if proc is None:
        return False
    t0 = time.time()
    if not wait_healthy(proc, timeout):
        return False
    t1 = time.time()
    log(f"   model loaded in {t1 - t0:.0f} s")
    if not self_test(proc):
        return False
    log(f"   test request{'' if NATIVE else 's'} answered in {time.time() - t1:.0f} s")
    n = getattr(proc, "check_parallel", 0)
    if n > 1:
        if not parallel_ok(n):
            log("!! this server mixes up requests run together; next: one at a time")
            return False
        log(f"   {n} requests at once: all answered correctly")
    return True


def pipeline_note(server_log):
    """On multi-GPU: whether llama.cpp could make room for pipeline parallelism (both GPUs reading a long
    prompt at once), from the last such line of its log; None if it doesn't say."""
    try:
        with open(server_log, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - (1 << 20)))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    on, off = text.rfind("pipeline parallelism enabled"), text.rfind("without pipeline parallelism")
    if on < 0 and off < 0:
        return None
    return (">> both GPUs read prompts together (pipeline parallelism)" if on > off else
            ">> one GPU at a time reads prompts: no room for pipeline parallelism's buffers")


STAMP = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ")       # the prefix popen_stamped adds


def log_excerpt(path, n=15):
    """The lines around the last real error in the log (the message, not the backtrace under it)."""
    lines = open(path, errors="replace").readlines()[-400:]
    frame = re.compile(r"^\s*(/\S+\(|#\d+\s|\[0x)|\(\+0x[0-9a-f]+\)")
    hits = [i for i, l in enumerate(lines) if not frame.search(STAMP.sub("", l))
            and re.search(r"error|assert|abort|fail|out of memory|exception|what\(\)", l, re.I)]
    if not hits:
        return "".join(lines[-n:])
    h = hits[-1]
    return "".join(lines[max(0, h - 6):h + 4])


def stop(proc):
    """Kill the server and everything it spawned (vLLM runs its engine in child processes)."""
    if proc is None:
        return
    try:
        os.killpg(proc.pid, 9)
    except (ProcessLookupError, PermissionError):
        proc.kill()
    proc.wait()
    time.sleep(3)


def start_tunnel():
    tok, dom = secret("NGROK_AUTHTOKEN"), secret("NGROK_DOMAIN")
    log_path = LOG_DIR / "tunnel.log"
    if tok and dom:
        install_tunnel_bin("ngrok")
        ngrok = shutil.which("ngrok") or str(ROOT / "bin/ngrok")
        dom = dom.replace("https://", "").strip("/")
        p = subprocess.Popen([ngrok, "http", f"127.0.0.1:{PORT}", "--url", f"https://{dom}",
                              "--authtoken", tok, "--log", "stdout"],
                             stdout=open(log_path, "ab"), stderr=subprocess.STDOUT)
        for _ in range(15):
            time.sleep(2)
            if ngrok_holds(p, f"https://{dom}") and public_ok(f"https://{dom}"):
                return p, f"https://{dom}"
        p.kill(); p.wait()
        tail = "".join(open(log_path, errors="replace").readlines()[-6:])
        if "ERR_NGROK_334" in tail:                  # another server of yours already holds the URL
            log(f"!! https://{dom} is already served by another running server: this one gets a"
                " Cloudflare quick tunnel: run qurl with it on your computer (see the URL below)")
        else:
            log(f"!! ngrok did not come up (wrong token/domain? another ngrok session?):\n{tail}"
                "!! falling back to a Cloudflare quick tunnel: its URL changes every run")
    else:
        missing = [n for n, v in (("NGROK_AUTHTOKEN", tok), ("NGROK_DOMAIN", dom)) if not v]
        where = ("Kaggle: Add-ons > Secrets, tick 'Attached' for each" if PLATFORM == "kaggle"
                 else "secret missing, or its 'Notebook access' is off")
        log(f"!! {' and '.join(missing)} not found ({where}) -> Cloudflare quick tunnel:"
            " its URL changes every run")
    install_tunnel_bin("cloudflared")
    open(log_path, "w").close()
    p = subprocess.Popen([str(ROOT / "bin/cloudflared"), "tunnel", "--no-autoupdate",
                          "--url", f"http://127.0.0.1:{PORT}"],
                         stdout=open(log_path, "ab"), stderr=subprocess.STDOUT)
    for _ in range(60):
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", log_path.read_text())
        if m:
            return p, m.group(0)
        time.sleep(1)
    return p, None


def ngrok_holds(proc, url):
    """True if this ngrok process is serving `url`. Checked through ngrok's local agent API, because
    the URL itself may answer from another of your servers that already holds it (ERR_NGROK_334)."""
    if proc.poll() is not None:
        return False
    for path, field in (("endpoints", "url"), ("tunnels", "public_url")):    # tunnels: older agents
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:4040/api/{path}", timeout=3) as r:
                return any(e.get(field, "").rstrip("/") == url for e in json.load(r).get(path, []))
        except Exception:
            continue
    return False


def public_ok(url):
    try:
        req = urllib.request.Request(f"{url}/v1/models", headers={
            "Authorization": f"Bearer {API_KEY}", "ngrok-skip-browser-warning": "1"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception:
        return False


BANNER_SHOWN = False


def banner(url, a, p, tailnet=None):
    """url is the public URL, or None for a server on the tailnet only."""
    log(f"READY {url or 'no public URL'}" + (f", tailnet {tailnet}/v1" if tailnet else "")
        + f", {MODEL_ALIAS} {p['quant']}, context {a['ctx']}, MTP {a['mtp']}", show=False)
    print("\n" + "=" * 72)
    if url:
        print(f"  READY   base URL : {url}/v1")
    else:
        print("  READY   on your tailnet only (the ngrok URL stays free for a Kaggle server)")
    if tailnet:
        print(f"          tailnet  : {tailnet}/v1   ({p['name']}; clients pick among servers by themselves)")
    print(f"          model    : {MODEL_ALIAS}  ({p['quant']})   context: {a['ctx']} tokens   MTP: {a['mtp']}")
    global BANNER_SHOWN
    if not BANNER_SHOWN:                             # first READY only, not tunnel re-banners
        BANNER_SHOWN = True
        print(f"          started in {int(time.time() - T0) // 60} min {int(time.time() - T0) % 60} s")
        if SPEED:
            print(f"          speed    : {SPEED}")
    print("          api key  : " + ("(your QWEN_API_KEY secret)" if secret("QWEN_API_KEY") else API_KEY))
    print(f"  Test:  curl {url or tailnet}/v1/models -H \"Authorization: Bearer $COLAB_QWEN_KEY\"")
    print("  Clients read the context size from the server (qctx); nothing to change.")
    if url and "trycloudflare.com" in url and not tailnet:
        print(f"  Temporary URL. On your computer run:  qurl {url}")
    print("=" * 72 + "\n", flush=True)


def status_line(srv, ts, misses, tun=True):
    """One line of health numbers for supervisor.log."""
    parts = [f"server {'up' if srv.poll() is None else 'down'}",
             "public URL " + ("off" if tun is None else "ok" if not misses else f"{misses} failed checks in a row"),
             "tailnet " + ("off" if ts is None else "up" if ts.poll() is None else "down")]
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/slots", headers={"Authorization": f"Bearer {API_KEY}"})
        with urllib.request.urlopen(req, timeout=5) as r:
            slots = json.load(r)
        parts.append(f"slots busy {sum(bool(x.get('is_processing')) for x in slots)}/{len(slots)}")
    except Exception:
        pass                                      # vLLM has no /slots
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for i, line in enumerate(out.strip().splitlines()):
            used, total, util = [x.strip() for x in line.split(",")]
            parts.append(f"gpu{i} {used}/{total} MiB {util}%")
    if Path("/proc/meminfo").exists():
        mem = {k: int(v.split()[0]) for k, v in (l.split(":", 1) for l in open("/proc/meminfo"))}
        parts.append(f"ram free {mem['MemAvailable'] / 2**20:.1f}/{mem['MemTotal'] / 2**20:.1f} GB")
    parts.append(f"load {os.getloadavg()[0]:.1f}")
    return "status: " + ", ".join(parts)


def serve(start, attempts, p, server_log, timeout=900):
    """Start the first config that comes up healthy, open the tunnel, then supervise both forever.
    start(attempt) launches the server for one config and returns its Popen, or None if it can't."""
    idx = 0
    while idx < len(attempts):
        srv = start(attempts[idx])
        if up(srv, timeout):
            break
        stop(srv)
        log(f"!! failed to load; from {server_log}:\n" + log_excerpt(server_log))
        idx += 1
    else:
        raise SystemExit(f"the server would not start with any config; see the log above ({server_log}).")
    if attempts[idx].get("ts") and pipeline_note(server_log):
        log(pipeline_note(server_log))

    ts, tailnet = start_tailnet(p["name"])
    tun, url = None, None
    if tailnet:                                   # clients reach it on the tailnet: ngrok stays free for Kaggle
        log(">> on the tailnet only: the ngrok URL is left for a Kaggle server")
    else:
        tun, url = start_tunnel()
        if not url:
            raise SystemExit(f"tunnel failed; see {LOG_DIR/'tunnel.log'}")
    banner(url, attempts[idx], p, tailnet)

    misses, crashes, last_status = 0, [], 0
    while True:                                   # supervise forever
        time.sleep(30)
        for f in LOG_DIR.glob("*.log"):
            if rotate(f):
                log(f"rotated {f.name} (over {LOG_MAX_BYTES >> 20} MB)", show=False)
        if time.time() - last_status >= STATUS_EVERY:
            last_status = time.time()
            log(status_line(srv, ts, misses, tun), show=False)
        if srv.poll() is not None:
            log(f"!! server exited ({srv.returncode}); from {server_log}:\n" + log_excerpt(server_log))
            stop(srv)                             # its leftover workers may still hold the GPU/TPU
            crashes = [t for t in crashes if time.time() - t < 900] + [time.time()]
            if len(crashes) >= 2 and idx + 1 < len(attempts):   # same config keeps dying -> next one
                idx, crashes = idx + 1, []
                log(f"!! crashed twice in 15 min; switching to {attempts[idx]}")
            srv = start(attempts[idx])
            while not up(srv, timeout) and idx + 1 < len(attempts):
                stop(srv); idx += 1
                srv = start(attempts[idx])
            banner(url, attempts[idx], p, tailnet)
        if ts is not None and ts.poll() is not None:
            log("!! tailscaled exited; rejoining the tailnet")
            ts, tailnet = start_tailnet(p["name"])
            if not tailnet and tun is None:       # off the tailnet: unreachable without a public URL
                log("!! could not rejoin the tailnet; opening a public URL instead")
                tun, url = start_tunnel()
                if url:
                    banner(url, attempts[idx], p, tailnet)
        if tun is None:
            continue
        misses = 0 if public_ok(url) else misses + 1
        if misses:
            log(f"!! public URL check failed ({misses} in a row): {url}/v1/models", show=False)
        if tun.poll() is not None or misses >= 3:
            log("!! tunnel down; restarting")
            tun.kill(); tun.wait()
            tun, new_url = start_tunnel()
            if new_url and new_url != url:
                url = new_url
                banner(url, attempts[idx], p, tailnet)
            misses = 0


# ----------------------------- entry points --------------------------------

def main_gpu():
    g = gpus()
    p = plan(g)
    p["name"] = node_name(gpu_label(g))
    cc = min(x["cc"] for x in g)
    log(f">> {PLATFORM}: {len(g)}x {g[0]['name']} ({sum(x['vram'] for x in g)/1e9:.1f} GB, sm_{cc})"
        f"  ->  {p['quant']} ({p['size']/1e9:.1f} GB) @ {p['ctx']} ctx  [workdir {ROOT}]")

    with ThreadPoolExecutor(max_workers=1) as pool:             # download the model while installing llama.cpp
        model_job = pool.submit(install_model, p)
        server, ld = install_llama(cc)
        model = model_job.result()
    tmpl = chat_template()

    # Spare VRAM -> bigger prompt-processing batches (prefill dominates agentic coding).
    spare = p["budget"] - need(p["size"], p["ctx"])
    # 1024 is already inside GPU_OVERHEAD. 2048 is faster but doubles the MTP draft buffer, which on
    # multi-GPU all lands on the last GPU: try it first, the self-test drops to 1024 if it doesn't fit.
    ubs = [2048, 1024] if spare > 1.5e9 else [1024]
    attempts = [dict(ctx=p["ctx"], mtp=m, ub=u) for m in (True, False) for u in ubs]
    attempts += [dict(ctx=c, mtp=True, ub=1024) for c in CTX_STEPS if c < p["ctx"]][:3]
    for a in attempts:
        a["ts"] = tensor_split(g, a["mtp"], a["ub"])

    env = dict(os.environ, LD_LIBRARY_PATH=ld, CUDA_CACHE_MAXSIZE=str(4 << 30))  # keep all JIT'd kernels
    server_log = LOG_DIR / "llama-server.log"
    dio = direct_read(model)
    if dio:
        log(">> RAM can't keep the model cached: llama-server reads it straight from disk (--load-mode dio)")

    def start(a):
        log(f">> llama-server ctx={a['ctx']} mtp={a['mtp']} ubatch={a['ub']}"
            + (f" split={a['ts']}" if a["ts"] else "") + f"  (log: {server_log})")
        return popen_stamped(server_cmd(server, model, a["ctx"], a["mtp"], a["ub"], tmpl, a["ts"], dio), server_log,
                             env=env)

    serve(start, attempts, p, server_log)


def main_tpu():
    log(f">> {PLATFORM}: TPU found -> vllm-tpu (installing)  [workdir {ROOT}]")
    hf_cli()                                          # hf and uv, before the threads below use them
    ver = latest_vllm_tpu() if VLLM_TPU_VERSION == "latest" else VLLM_TPU_VERSION
    if not ver:
        sys.exit("!! could not look up the latest vllm-tpu; set QWEN_VLLM_TPU to a version.")
    pool = ThreadPoolExecutor(max_workers=2)
    weights_job = pool.submit(install_tpu_weights)    # attached (checked) or downloaded: start it now
    cache_job = pool.submit(fetch_xla_cache, ver)     # graphs compiled by earlier sessions
    t0 = time.time()
    if not install_vllm_tpu(ver):
        sys.exit(f"!! could not install vllm-tpu {ver}; see the output above.")
    log(f">> vllm-tpu {ver} installed in {time.time() - t0:.0f} s")
    n, kind = tpu_devices(tpu_py(ver))
    log(f">> {PLATFORM}: {n}x {kind}  ->  {TPU_HF_REPO} bf16 @ {TPU_CTX} ctx")
    model = weights_job.result()
    cache_job.result()
    pool.shutdown()
    tmpl = chat_template()
    server_log = LOG_DIR / "vllm.log"

    def start(a):
        cached = fetch_xla_cache(a["ver"])
        log(f">> vllm-tpu {a['ver']} ctx={a['ctx']}  ("
            + ("loading the weights and the compiled graphs: a few min" if cached else
               "loading the weights, then compiling TPU graphs: ~20-40 min") + f"; log: {server_log})")
        log(f"   {a['seqs']} requests at a time, prefix caching off" if a["seqs"] > 1 else
            "   one request at a time" + (", prefix caching on" if prefix_caching_ok(a["ver"]) else ""))
        proc = popen_stamped(tpu_server_cmd(a["ver"], model, a["ctx"], tmpl, a["seqs"]), server_log,
                             env=tpu_env(a["ver"]))
        proc.check_parallel = a["seqs"]
        return proc

    ctxs = [TPU_CTX] + ([131072] if TPU_CTX > 131072 else [])   # out of HBM at full context -> smaller
    seqs = [TPU_SEQS] + ([1] if TPU_SEQS > 1 else [])   # batching that mixes up requests -> one at a time
    attempts = [dict(ver=ver, ctx=c, mtp=False, seqs=q) for c in ctxs for q in seqs]
    serve(start, attempts, dict(quant="bf16", name=node_name("tpu")), server_log, timeout=5400)


def main():
    killed = False
    for pat in ("llama-server", "ngrok http", "cloudflared tunnel", "tailscaled --tun",   # clean up a previous run
                "vllm.entrypoints.openai.api_server", "VLLM::"):
        killed |= subprocess.run(["pkill", "-f", pat]).returncode == 0
    if killed:
        time.sleep(5)                       # let the old server release the GPU/TPU
    if not shutil.which("nvidia-smi") and has_tpu():
        main_tpu()
    else:
        main_gpu()


if __name__ == "__main__":
    main()

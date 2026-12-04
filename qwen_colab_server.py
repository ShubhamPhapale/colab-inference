"""
Qwen3.8-27B -> private OpenAI-compatible API (for opencode agentic coding) on free/cheap
notebook GPUs: Colab (T4 / L4 / A100), Kaggle (2x T4 / P100), or any Linux+NVIDIA box.

Hardware-aware: detects the GPUs, then picks the best quant + context that fit, the right
llama.cpp binary, and agentic-coding server settings. Safe to re-run after any restart.

Run in a notebook cell:  %run qwen_colab_server.py      (the repo's notebook does this)

Secrets (Colab: key icon "Secrets"; Kaggle: Add-ons -> Secrets; elsewhere: env vars):
  QWEN_API_KEY     your API key (openssl rand -hex 32)   - required for a stable key
  NGROK_AUTHTOKEN  ngrok authtoken                        - for a stable URL
  NGROK_DOMAIN     your free ngrok static domain          - for a stable URL
  HF_TOKEN         optional
Overrides (env vars or edit below): QWEN_QUANT=IQ3_XS  QWEN_CTX=32768  QWEN_REASONING=low
"""
import json, os, re, secrets, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from pathlib import Path

# ----------------------------- config ---------------------------------------
HF_REPO     = "bartowski/Qwen3.8-27B-GGUF"
MODEL_ALIAS = "qwen3.8-27b"
QUANT       = os.environ.get("QWEN_QUANT", "auto")        # auto | e.g. IQ3_XS, Q4_K_M, Q6_K
CTX         = int(os.environ.get("QWEN_CTX", "0"))        # 0 = auto (largest sensible that fits)
REASONING   = os.environ.get("QWEN_REASONING", "low")     # minimal|low|medium|high|xhigh|max
PORT        = 8091                                     # 8080 is taken by Colab itself
LLAMA_TAG   = "b12966"
# -----------------------------------------------------------------------------

# Qwen3.8-27B architecture (config.json): 16 of 64 layers are full attention, 4 KV heads x 256 dim;
# the other 48 are linear attention with a fixed-size recurrent state per sequence.
KV_BYTES_PER_TOKEN = 16 * 2 * 4 * 256 * 34 / 32          # q8_0 K+V cache  ~= 34.8 KB/token
STATE_BYTES_PER_SEQ = 48 * 48 * 128 * 128 * 4            # recurrent state ~= 151 MB per slot
N_SLOTS = 2                                              # main agent + side requests (titles etc.)
# Calibrated on a Colab T4 (48k ctx, ubatch 1024, MTP): nvidia-smi total minus what's
# actually usable, plus CUDA context, compute buffers and the MTP draft context.
GPU_OVERHEAD = 0.95e9                                    # per GPU
SAFETY = 0.3e9                                           # headroom
# Best quality first. Never go below IQ3_XXS: tool-calling falls apart at 2-bit.
QUANT_LADDER = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "IQ3_M", "IQ3_XS", "IQ3_XXS"]
CTX_STEPS = [131072, 98304, 65536, 49152, 40960, 32768, 24576, 16384]
MIN_GOOD_CTX = 32768        # agentic coding (opencode's prompt + tools ~10k) needs at least this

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
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def fetch(url, dest):
    tmp = Path(str(dest) + ".part")
    sh(["curl", "-fL", "--retry", "5", "-sS", "-o", str(tmp), url])
    tmp.rename(dest)


def pick_root():
    """Largest-free-space writable dir (Kaggle's /kaggle/working is capped at 20 GB)."""
    cands = [p for p in ("/content", "/kaggle/tmp", "/tmp", str(Path.home())) if Path(p).is_dir()]
    best = max(cands, key=lambda p: shutil.disk_usage(p).free)
    return Path(best) / "llm"


ROOT = pick_root()
LOG_DIR = ROOT / "logs"; LOG_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------- hardware plan ---------------------------------
def gpus():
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


# ----------------------------- install ---------------------------------------
def install_llama(cc):
    """Official llama.cpp CUDA build. It ships PTX for sm_50..sm_90, so the NVIDIA driver
    JIT-compiles kernels for GPUs without native code (e.g. T4 sm_75) on first use: ~1-3 min
    once per runtime, cached in ~/.nv/ComputeCache. Falls back to a source build if the GPU
    still isn't visible. Returns (llama-server path, LD_LIBRARY_PATH)."""
    bin_dir = ROOT / "bin" / LLAMA_TAG
    server = bin_dir / "llama-server"
    ld = (f"{bin_dir}:/usr/lib64-nvidia:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:"
          "/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""))
    env = dict(os.environ, LD_LIBRARY_PATH=ld)

    def sees_gpu():
        out = subprocess.run([str(server), "--list-devices"], capture_output=True, text=True, env=env).stdout
        return "CUDA" in out

    if server.exists() and sees_gpu():
        return server, ld
    bin_dir.mkdir(parents=True, exist_ok=True)
    try:
        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
        tgz = ROOT / "bin" / "dl.tar.gz"
        for name in (f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                     f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            fetch(f"{base}/{name}", tgz)
            with tarfile.open(tgz) as t:
                for m in t.getmembers():                   # flatten into bin_dir
                    if m.isfile() or m.issym():
                        m.name = Path(m.name).name
                        t.extract(m, bin_dir, filter="data")
            tgz.unlink()
        if sees_gpu():
            return server, ld
        print(f"!! official llama.cpp build can't see this GPU (sm_{cc})")
    except Exception as e:
        print(f"!! llama.cpp download failed: {e}")
    print(f">> building llama.cpp from source for sm_{cc} (slow: ~1h on 2 vCPUs)")
    src = ROOT / "src"
    if not src.exists():
        sh(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG, "https://github.com/ggml-org/llama.cpp", str(src)])
    sh(["cmake", "-S", str(src), "-B", str(src / "build"), "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cc}",
        "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DGGML_NATIVE=OFF",
        "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_BUILD_TYPE=Release"], stdout=subprocess.DEVNULL)
    sh(["cmake", "--build", str(src / "build"), f"-j{os.cpu_count() + 1}", "--target", "llama-server"],
       stdout=subprocess.DEVNULL)
    shutil.copy2(src / "build/bin/llama-server", server)
    return server, ld


def install_model(p):
    path = ROOT / "models" / p["file"]
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for old in path.parent.glob("*.gguf"):          # switched quant: free the disk
        old.unlink()
    if not shutil.which("hf"):
        sh(f"{sys.executable} -m pip install -q 'huggingface_hub[hf_xet]'")
    env = dict(os.environ)
    if secret("HF_TOKEN"):
        env["HF_TOKEN"] = secret("HF_TOKEN")
    sh(["hf", "download", HF_REPO, "--include", p["file"], "--local-dir", str(path.parent)], env=env)
    return path


SYS_RAISE = "{{- raise_exception('System message must be at the beginning.') }}"


def chat_template(model):
    """Qwen's template rejects a system message anywhere but first, and Claude Code sends several
    (llama-server's /v1/messages turns each system block into one) -> 'Jinja Exception: System message
    must be at the beginning'. Render the extra ones as ordinary system turns instead."""
    out = ROOT / "chat_template.jinja"
    try:
        try:
            from gguf import GGUFReader
        except ImportError:
            sh(f"{sys.executable} -m pip install -q gguf")
            from gguf import GGUFReader
        f = GGUFReader(str(model)).fields["tokenizer.chat_template"]
        t = bytes(f.parts[f.data[0]]).decode()
    except Exception as e:
        print(f"!! could not read the chat template ({e}); using the built-in one", flush=True)
        return None
    if SYS_RAISE not in t:
        return None
    out.write_text(t.replace(SYS_RAISE, "{{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}"))
    return out


def install_tunnel_bin(kind):
    if kind == "ngrok" and not shutil.which("ngrok") and not (ROOT / "bin/ngrok").exists():
        fetch("https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz", ROOT / "bin/ngrok.tgz")
        with tarfile.open(ROOT / "bin/ngrok.tgz") as t:
            t.extractall(ROOT / "bin", filter="data")
    if kind == "cloudflared" and not (ROOT / "bin/cloudflared").exists():
        fetch("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
              ROOT / "bin/cloudflared")
        os.chmod(ROOT / "bin/cloudflared", 0o755)


# ----------------------------- server ----------------------------------------
API_KEY = secret("QWEN_API_KEY")
if not API_KEY:
    API_KEY = "sk-" + secrets.token_urlsafe(24)
    print("!! No QWEN_API_KEY secret - generated a temporary key (changes on every restart).")


def server_cmd(server, model, ctx, mtp, ubatch, tmpl=None):
    cmd = [str(server), "-m", str(model), "--alias", MODEL_ALIAS,
           "--host", "127.0.0.1", "--port", str(PORT), "--api-key", API_KEY,
           "-ngl", "all", "-fa", "on",
           "-c", str(ctx), "-np", str(N_SLOTS), "-kvu",     # slots share one KV pool: side requests
           "-ctk", "q8_0", "-ctv", "q8_0",                  # don't evict the agent's prompt cache
           "-ub", str(ubatch), "-b", str(max(2048, ubatch)),
           "--cache-ram", "4096",                           # host-RAM prompt cache
           "--jinja", "--reasoning-effort", REASONING,
           "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
           "--no-ui", "--no-mmproj"]                        # API only: no web chat page on the public URL
    if mtp:
        cmd += ["--spec-type", "draft-mtp"]
    if tmpl:
        cmd += ["--chat-template-file", str(tmpl)]
    return cmd


def wait_healthy(proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


# ----------------------------- tunnel ----------------------------------------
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
            if public_ok(f"https://{dom}"):
                return p, f"https://{dom}"
        p.kill(); p.wait()
        tail = "".join(open(log_path, errors="replace").readlines()[-6:])
        print(f"!! ngrok did not come up (another ngrok session running? wrong token/domain?):\n{tail}"
              "!! falling back to a Cloudflare quick tunnel: its URL changes every run", flush=True)
    else:
        missing = [n for n, v in (("NGROK_AUTHTOKEN", tok), ("NGROK_DOMAIN", dom)) if not v]
        print(f"!! {' and '.join(missing)} not found (" + ("Kaggle: Add-ons > Secrets, tick 'Attached' for each" if PLATFORM == "kaggle" else "secret missing, or its 'Notebook access' is off") + ")"
              " -> Cloudflare quick tunnel: its URL changes every run", flush=True)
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


def public_ok(url):
    try:
        req = urllib.request.Request(f"{url}/v1/models", headers={
            "Authorization": f"Bearer {API_KEY}", "ngrok-skip-browser-warning": "1"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception:
        return False


def banner(url, a, p):
    print("\n" + "=" * 72)
    print(f"  READY   base URL : {url}/v1")
    print(f"          model    : {MODEL_ALIAS}  ({p['quant']})   context: {a['ctx']} tokens   MTP: {a['mtp']}")
    print("          api key  : " + ("(your QWEN_API_KEY secret)" if secret("QWEN_API_KEY") else API_KEY))
    print(f"  Test:  curl {url}/v1/models -H \"Authorization: Bearer $COLAB_QWEN_KEY\"")
    print("  Mac clients read the context size from the server (qctx); nothing to change.")
    if "trycloudflare.com" in url:
        print(f"  Temporary URL. On your Mac run:  qurl {url}")
    print("=" * 72 + "\n", flush=True)


# ----------------------------- main ------------------------------------------
def main():
    for pat in ("llama-server", "ngrok http", "cloudflared tunnel"):     # clean up a previous run
        subprocess.run(["pkill", "-f", pat])
    g = gpus()
    p = plan(g)
    cc = min(x["cc"] for x in g)
    print(f">> {PLATFORM}: {len(g)}x {g[0]['name']} ({sum(x['vram'] for x in g)/1e9:.1f} GB, sm_{cc})"
          f"  ->  {p['quant']} ({p['size']/1e9:.1f} GB) @ {p['ctx']} ctx  [workdir {ROOT}]", flush=True)

    res = {}
    t = threading.Thread(target=lambda: res.update(model=install_model(p))); t.start()
    server, ld = install_llama(cc); t.join()
    model = res["model"]
    tmpl = chat_template(model)

    # Spare VRAM -> bigger prompt-processing batches (prefill dominates agentic coding).
    spare = p["budget"] - need(p["size"], p["ctx"])
    ub = 2048 if spare > 1.5e9 else 1024      # 1024 is already inside GPU_OVERHEAD
    attempts = [dict(ctx=p["ctx"], mtp=True, ub=ub), dict(ctx=p["ctx"], mtp=False, ub=ub)]
    attempts += [dict(ctx=c, mtp=True, ub=1024) for c in CTX_STEPS if c < p["ctx"]][:3]

    env = dict(os.environ, LD_LIBRARY_PATH=ld, CUDA_CACHE_MAXSIZE=str(4 << 30))  # keep all JIT'd kernels
    log = LOG_DIR / "llama-server.log"
    srv = None

    def start(a):
        print(f">> llama-server ctx={a['ctx']} mtp={a['mtp']} ubatch={a['ub']}  (log: {log})", flush=True)
        return subprocess.Popen(server_cmd(server, model, a["ctx"], a["mtp"], a["ub"], tmpl), env=env,
                                stdout=open(log, "ab"), stderr=subprocess.STDOUT)

    idx = 0
    while idx < len(attempts):
        srv = start(attempts[idx])
        if wait_healthy(srv):
            break
        srv.kill(); srv.wait()
        print("!! failed to load; last log lines:\n" + "".join(open(log, errors="replace").readlines()[-12:]))
        idx += 1
    else:
        raise SystemExit("llama-server would not start with any config; see log above.")

    tun, url = start_tunnel()
    if not url:
        raise SystemExit(f"tunnel failed; see {LOG_DIR/'tunnel.log'}")
    banner(url, attempts[idx], p)

    misses = 0
    while True:                                   # supervise forever
        time.sleep(30)
        if srv.poll() is not None:
            print(f"!! llama-server exited ({srv.returncode}); restarting", flush=True)
            srv = start(attempts[idx])
            if not wait_healthy(srv) and idx + 1 < len(attempts):
                srv.kill(); srv.wait(); idx += 1
                srv = start(attempts[idx]); wait_healthy(srv)
        misses = 0 if public_ok(url) else misses + 1
        if tun.poll() is not None or misses >= 3:
            print("!! tunnel down; restarting", flush=True)
            tun.kill(); tun.wait()
            tun, new_url = start_tunnel()
            if new_url and new_url != url:
                url = new_url
                banner(url, attempts[idx], p)
            misses = 0


if __name__ == "__main__":
    main()

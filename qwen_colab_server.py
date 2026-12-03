"""
Qwen3.8-27B on a Colab T4  ->  OpenAI-compatible API over a public HTTPS URL.

Run from a Colab cell:   %run /content/llm/qwen_colab_server.py
(or paste into a cell). Safe to re-run after any runtime restart: it re-downloads
what's missing (~3-5 min cold start), then supervises llama-server + tunnel
forever, restarting either one if it dies.

Colab Secrets (key icon in the left sidebar; enable "Notebook access"):
  QWEN_API_KEY     any long random string - this is the API key opencode uses
  NGROK_AUTHTOKEN  from https://dashboard.ngrok.com/get-started/your-authtoken
  NGROK_DOMAIN     your free static domain, e.g. foo-bar-baz.ngrok-free.app
                   (dashboard.ngrok.com -> Domains). Same URL after every restart.
  HF_TOKEN         optional, faster/unthrottled Hugging Face downloads
If NGROK_* are missing it falls back to a Cloudflare quick tunnel (no account,
but the URL changes on every restart).
"""
import json, os, re, secrets, shutil, subprocess, sys, tarfile, threading, time, urllib.request
from pathlib import Path

# ----------------------------- config ---------------------------------------
LLAMA_TAG   = "b12966"                       # llama.cpp release to build / download
# Official prebuilt CUDA binaries skip the T4's sm_75, so we use our own build, published
# as a release asset on this repo (seconds to download) - falls back to building (~slow).
BIN_REPO    = "ShubhamPhapale/colab-inference"
BIN_ASSET   = f"llama-server-{LLAMA_TAG}-cuda-sm75.tar.gz"
HF_REPO     = "bartowski/Qwen3.8-27B-GGUF"
QUANT_FILE  = "Qwen3.8-27B-IQ3_XS.gguf"      # 12.8 GB - largest that fits T4 with 32k ctx
MODEL_ALIAS = "qwen3.8-27b"
CTX         = 32768                          # tried first; supervisor steps down if OOM
REASONING   = "low"                          # minimal|low|medium|high|xhigh|max (T4 is slow: keep low)
PORT        = 8080
ROOT        = Path("/content/llm")
# -----------------------------------------------------------------------------

BIN_DIR   = ROOT / "bin" / f"llama-{LLAMA_TAG}-sm75"
MODEL     = ROOT / "models" / QUANT_FILE
LOG_DIR   = ROOT / "logs"; LOG_DIR.mkdir(parents=True, exist_ok=True)


def secret(name):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return os.environ.get(name)


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def fetch(url, dest):
    tmp = Path(str(dest) + ".part")
    sh(["curl", "-fL", "--retry", "5", "-o", str(tmp), url])
    tmp.rename(dest)


# ----------------------------- install ---------------------------------------
def install_llama():
    if (BIN_DIR / "llama-server").exists():
        return
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    tgz = ROOT / "bin" / BIN_ASSET
    try:
        fetch(f"https://github.com/{BIN_REPO}/releases/download/llama-{LLAMA_TAG}-sm75/{BIN_ASSET}", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(BIN_DIR, filter="data")
        tgz.unlink()
        return
    except Exception as e:
        print(f"!! prebuilt download failed ({e}); building llama.cpp from source for sm_75 - this is slow")
    src = ROOT / "src"
    if not src.exists():
        sh(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG,
            "https://github.com/ggml-org/llama.cpp", str(src)])
    sh(["cmake", "-S", str(src), "-B", str(src / "build"), "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DGGML_NATIVE=OFF",
        "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_BUILD_TYPE=Release"], stdout=subprocess.DEVNULL)
    sh(["cmake", "--build", str(src / "build"), f"-j{os.cpu_count() + 1}", "--target", "llama-server"],
       stdout=subprocess.DEVNULL)
    shutil.copy2(src / "build/bin/llama-server", BIN_DIR / "llama-server")


def install_model():
    if MODEL.exists():
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if not shutil.which("hf"):
        sh(f"{sys.executable} -m pip install -q 'huggingface_hub[hf_xet]'")
    env = dict(os.environ)
    if secret("HF_TOKEN"):
        env["HF_TOKEN"] = secret("HF_TOKEN")
    sh(["hf", "download", HF_REPO, "--include", QUANT_FILE, "--local-dir", str(MODEL.parent)], env=env)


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
    print("!! No QWEN_API_KEY secret set - generated a temporary one (changes on restart).")

# Each attempt is tried in order until one loads; a crash later restarts the same attempt.
ATTEMPTS = [
    dict(ctx=CTX, mtp=True),
    dict(ctx=CTX, mtp=False),            # in case MTP drafting misbehaves on this build/GPU
    dict(ctx=24576, mtp=False),
    dict(ctx=16384, mtp=False),
]


def server_cmd(a):
    cmd = [str(BIN_DIR / "llama-server"),
           "-m", str(MODEL), "--alias", MODEL_ALIAS,
           "--host", "127.0.0.1", "--port", str(PORT),
           "--api-key", API_KEY,
           "-ngl", "all", "-fa", "on",
           "-c", str(a["ctx"]), "-np", "1",
           "-ctk", "q8_0", "-ctv", "q8_0",          # halves KV cache vs f16
           "--cache-ram", "4096",                   # host-RAM prompt cache (survives opencode's side requests)
           "--jinja", "--reasoning-effort", REASONING,
           "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0",
           "--no-ui", "--no-mmproj"]   # API only: no web chat page on the public URL
    if a["mtp"]:
        cmd += ["--spec-type", "draft-mtp"]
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


def start_server(idx):
    env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib64-nvidia:/usr/local/cuda/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""))
    a = ATTEMPTS[idx]
    log = open(LOG_DIR / "llama-server.log", "ab")
    print(f"\n>> starting llama-server (ctx={a['ctx']}, mtp={a['mtp']}) - log: {LOG_DIR/'llama-server.log'}", flush=True)
    return subprocess.Popen(server_cmd(a), env=env, stdout=log, stderr=subprocess.STDOUT)


# ----------------------------- tunnel ----------------------------------------
def start_tunnel():
    """Returns (proc, public_url)."""
    tok, dom = secret("NGROK_AUTHTOKEN"), secret("NGROK_DOMAIN")
    log_path = LOG_DIR / "tunnel.log"
    if tok and dom:
        install_tunnel_bin("ngrok")
        ngrok = shutil.which("ngrok") or str(ROOT / "bin/ngrok")
        dom = dom.replace("https://", "").strip("/")
        p = subprocess.Popen([ngrok, "http", f"127.0.0.1:{PORT}", "--url", f"https://{dom}",
                              "--authtoken", tok, "--log", "stdout"],
                             stdout=open(log_path, "ab"), stderr=subprocess.STDOUT)
        time.sleep(4)
        return p, f"https://{dom}"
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


def banner(url, ctx):
    print("\n" + "=" * 72)
    print(f"  READY   base URL : {url}/v1")
    print(f"          model    : {MODEL_ALIAS}    context: {ctx} tokens")
    print(f"          api key  : (Colab secret QWEN_API_KEY)" if secret("QWEN_API_KEY") else f"          api key  : {API_KEY}")
    print("  Test from your Mac:")
    print(f"    curl {url}/v1/models -H 'Authorization: Bearer $COLAB_QWEN_KEY'")
    print("=" * 72 + "\n", flush=True)


# ----------------------------- main ------------------------------------------
def main():
    for pat in ("llama-server", "ngrok http", "cloudflared tunnel"):     # clean up a previous run
        subprocess.run(["pkill", "-f", pat])
    t = threading.Thread(target=install_model); t.start()   # model + binaries download in parallel
    install_llama(); t.join()

    idx, srv = 0, None
    while idx < len(ATTEMPTS):
        srv = start_server(idx)
        if wait_healthy(srv):
            break
        srv.kill(); srv.wait()
        print(f"!! attempt {idx} failed to load - last log lines:")
        print("".join(open(LOG_DIR / "llama-server.log", errors="replace").readlines()[-15:]))
        idx += 1
    else:
        raise SystemExit("llama-server would not start with any config; see logs above.")

    tun, url = start_tunnel()
    if not url:
        raise SystemExit(f"tunnel failed; see {LOG_DIR/'tunnel.log'}")
    banner(url, ATTEMPTS[idx]["ctx"])

    # Supervise forever. Keeping this cell running also keeps the runtime "busy".
    misses = 0
    while True:
        time.sleep(30)
        if srv.poll() is not None:
            print(f"!! llama-server exited ({srv.returncode}); restarting", flush=True)
            srv = start_server(idx)
            if not wait_healthy(srv) and idx + 1 < len(ATTEMPTS):
                srv.kill(); srv.wait(); idx += 1; srv = start_server(idx); wait_healthy(srv)
        misses = 0 if public_ok(url) else misses + 1
        if tun.poll() is not None or misses >= 3:
            print("!! tunnel down; restarting", flush=True)
            tun.kill(); tun.wait()
            tun, new_url = start_tunnel()
            if new_url and new_url != url:
                url = new_url
                banner(url, ATTEMPTS[idx]["ctx"])   # only happens on the Cloudflare fallback
            misses = 0


if __name__ == "__main__":
    main()

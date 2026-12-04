#!/usr/bin/env python3
"""Keeps one client session on one tailnet server, and moves it to another only when that server
stops answering.

The q* shortcuts start one relay per launch, point the client at it, and stop it when the client
exits:
    python3 qwen-relay.py --upstream http://100.x.y.z:8091 --name qwen-colab-t4 --port-file FILE

It listens on 127.0.0.1 (a free port, written to FILE as "<port> <pid>") and passes bytes through
unchanged. Each new connection goes to the current server. If that server can't be reached, the
relay asks Tailscale for the other qwen-* servers and moves to the one with the largest context
(only names containing $QWEN_SERVER, as for the shortcuts). A request in flight when its server
dies still fails; the client's retry goes to the new server.

One line per connection goes to ~/.config/colab-qwen/relay.log: first request line, bytes each
way, duration, and which side closed. Python 3.8+, standard library only.
"""
import argparse, asyncio, json, os, re, shutil, signal, socket, subprocess, time, traceback, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

SERVER_PORT = 8091                    # the servers' port on the tailnet (qwen_colab_server.py PORT)
CONNECT_TIMEOUT = 8                   # seconds before a server counts as not answering
# Largest TCP segment sent to a server. Tailscale's packets are up to 1280 bytes, and on some links
# (phone hotspots, mobile networks) full-size packets are dropped for minutes at a time while small
# ones get through. A request then never fully arrives: the server only gets the connection setup,
# closes it 5 s later, and the client sees "other side closed" with no reply. 1000 B segments stay
# well under that limit, for a few more packets per request. 0 leaves it to the system; Windows
# doesn't allow setting it.
MSS = int(os.environ.get("QWEN_RELAY_MSS", "1000"))
LOG = Path.home() / ".config" / "colab-qwen" / "relay.log"
LOG_MAX_BYTES = 5 << 20


def log(msg):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    with open(LOG, "a") as f:
        f.write(f"{stamp} [{os.getpid()}] {msg}\n")


# ----------------------------- finding another server ----------------------

def tailscale_cli():
    for c in (shutil.which("tailscale"), "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
              os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Tailscale", "tailscale.exe")):
        if c and os.path.exists(c):
            return c
    return None


def tailnet_servers(status):
    """(name, url) of each online qwen-* machine in `tailscale status --json` output whose name
    contains $QWEN_SERVER."""
    want = os.environ.get("QWEN_SERVER", "")
    found = []
    for peer in (status.get("Peer") or {}).values():
        name = (peer.get("DNSName") or "").split(".")[0]
        if name.startswith("qwen-") and want in name and peer.get("Online") and peer.get("TailscaleIPs"):
            found.append((name, f"http://{peer['TailscaleIPs'][0]}:{SERVER_PORT}"))
    return found


def context(url):
    """The context size the server at url reports, or None if it doesn't answer."""
    req = urllib.request.Request(f"{url}/v1/models",
                                 headers={"Authorization": "Bearer " + os.environ.get("COLAB_QWEN_KEY", "")})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            m = re.search(r'"(?:n_ctx|max_model_len)":(\d+)', r.read().decode(errors="replace"))
        return int(m.group(1)) if m else None
    except Exception:
        return None


def best_other_server(dead_url):
    """(name, url, context) of the answering server with the largest context, other than dead_url."""
    cli = tailscale_cli()
    if not cli:
        return None
    try:
        status = json.loads(subprocess.run([cli, "status", "--json"], capture_output=True, text=True,
                                           timeout=15).stdout)
    except (subprocess.SubprocessError, ValueError):
        return None
    cands = [(name, url) for name, url in tailnet_servers(status) if url != dead_url]
    with ThreadPoolExecutor(max_workers=8) as pool:
        ctxs = list(pool.map(lambda c: context(c[1]), cands))
    live = sorted(((ctx, name, url) for (name, url), ctx in zip(cands, ctxs) if ctx), reverse=True)
    return (live[0][1], live[0][2], live[0][0]) if live else None


# ----------------------------- the relay -----------------------------------

def host_port(url):
    m = re.fullmatch(r"https?://([^/:]+)(?::(\d+))?/?", url)
    return m.group(1), int(m.group(2) or 80)


async def pipe(src, dst, stats):
    """Copy src to dst until src ends, counting bytes; keep the first line seen (the request line)."""
    try:
        while True:
            data = await src.read(65536)
            if not data:
                break
            if not stats["head"]:
                stats["head"] = data.split(b"\r\n", 1)[0][:120].decode(errors="replace")
            stats["bytes"] += len(data)
            dst.write(data)
            await dst.drain()
        if dst.can_write_eof():
            dst.write_eof()
    except (ConnectionError, OSError):
        pass


class Relay:
    def __init__(self, url, name, find=best_other_server):
        self.url, self.name, self.find = url, name, find
        self.moving = asyncio.Lock()

    async def _open(self, url):
        host, port = host_port(url)
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), CONNECT_TIMEOUT)
        if MSS:
            try:     # after connecting: macOS refuses it before
                writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, MSS)
            except (AttributeError, OSError):
                pass
        return reader, writer

    async def connect(self):
        """A connection to the current server, moving to another one if it doesn't answer."""
        url = self.url
        try:
            return await self._open(url)
        except (OSError, asyncio.TimeoutError) as e:
            err = e
        async with self.moving:
            if self.url == url:                   # no other connection has moved us yet
                log(f"{self.name} ({url}) not answering ({type(err).__name__}); looking for another server")
                pick = await asyncio.get_running_loop().run_in_executor(None, self.find, url)
                if not pick:
                    log("no other server answers; staying, the client's retry will try it again")
                    return None
                self.name, self.url, ctx = pick
                log(f"moved to {self.name} ({self.url}), context {ctx}")
        try:
            return await self._open(self.url)
        except (OSError, asyncio.TimeoutError) as e:
            log(f"{self.name} ({self.url}) not answering either ({type(e).__name__})")
            return None

    async def handle(self, client_r, client_w):
        t0 = time.monotonic()
        up = await self.connect()
        if not up:
            client_w.close()
            return
        server_r, server_w = up
        name = f"{self.name} :{server_w.get_extra_info('sockname')[1]}"   # the port the server's logs show for us
        sent, got = {"bytes": 0, "head": ""}, {"bytes": 0, "head": ""}
        to_server = asyncio.ensure_future(pipe(client_r, server_w, sent))
        to_client = asyncio.ensure_future(pipe(server_r, client_w, got))
        done, _ = await asyncio.wait({to_server, to_client}, return_when=asyncio.FIRST_COMPLETED)
        # Logged as soon as one side closes: the client may exit, and the shortcut stop this relay,
        # before the other side has finished closing.
        log(f"{name}: {sent['head'] or '-'} | {sent['bytes']} B up, {got['bytes']} B down,"
            f" {time.monotonic() - t0:.1f} s, closed by {'client' if to_server in done else 'server'}")
        _, pending = await asyncio.wait({to_server, to_client}, timeout=60)   # the other side, normally at once
        for task in pending:
            task.cancel()
        for w in (server_w, client_w):
            w.close()


# ----------------------------- lifetime ------------------------------------

def alive(pid):
    """True while process pid runs (the shell that started the relay)."""
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000, False, pid)          # SYNCHRONIZE
        if not h:
            return False
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102      # WAIT_TIMEOUT: still running
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


async def serve(args):
    relay = Relay(args.upstream, args.name)
    server = await asyncio.start_server(relay.handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    tmp = Path(args.port_file + ".tmp")
    tmp.write_text(f"{port} {os.getpid()}\n")
    os.replace(tmp, args.port_file)                         # the shortcut never reads a half-written file
    log(f"listening on 127.0.0.1:{port} for {args.name} ({args.upstream}), segments up to {MSS or 'system'} B")
    while not args.parent or alive(args.parent):            # the shortcut stops us; this covers a closed terminal
        await asyncio.sleep(5)
    log("the shell that started this relay is gone; exiting")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--upstream", required=True, help="server URL, e.g. http://100.64.0.1:8091")
    ap.add_argument("--name", default="server", help="server name, for the log")
    ap.add_argument("--port-file", required=True, help='file to write "<port> <pid>" to once listening')
    ap.add_argument("--parent", type=int, default=0, help="exit when this process exits")
    args = ap.parse_args()
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl+C is for the client, not for us
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if LOG.exists() and LOG.stat().st_size > LOG_MAX_BYTES:
        os.replace(LOG, LOG.with_name(LOG.name + ".1"))
    try:
        asyncio.run(serve(args))
    except Exception:
        log("crashed:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

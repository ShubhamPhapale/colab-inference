#!/usr/bin/env python3
"""One local router for every client on this computer: each conversation stays on the server that
has it cached, new conversations (a new session, a subagent) go to the least busy server, and a
server is never sent more than fits in its memory at once.

The q* shortcuts start it when it isn't running and point every client at it:
    python3 qwen-router.py [--port 18091]
It listens on 127.0.0.1 and serves the same API as the servers, at the same paths.

Servers: every online qwen-* machine on your tailnet, plus the public URL (COLAB_QWEN_URL in
~/.config/colab-qwen/env). Checked when a shortcut starts, when a server stops answering, and every
5 min while requests come in: never while idle, so it doesn't use up free ngrok's request quota.

Each client launch (qpi, qclaude, ...) first gets a home server (GET /router/launch): one with room
for a new session beside the conversations cached there, then the one with the fewest sessions on
it, then the one with the most free room. With two empty servers, the first launch gets the larger
and the second the other. The launch is told that server's exact context and
talks to /l/<launch>/...; its first agent-sized conversation (the session itself) runs on its home,
and so does any later one with the same system prompt (the session after it compacted).

Each request is routed by its conversation: the system prompt plus the first message, which stay
the same for every turn of a conversation, and differ between conversations and subagents.
  - A known conversation goes back to its server, so the server reuses its cached prompt and only
    reads the new turn. It waits there while that server is full, and moves only if that server
    dies (the new server then reads the whole conversation once).
  - A new conversation (a subagent) goes, among the servers with room right now, first to one where
    it fits beside the conversations cached there (so none of them loses its cache), then to the one
    with the fewest sessions active on it (a session: 20 min; a subagent: 3 min), then to the one
    whose memory would be least full with it.
  - A llama.cpp server gets a request only while the requests it is running plus this one fit in
    its context; together they would overflow its shared memory,
    and it would fail all of them and drop their caches. A request waits up to 4 min for room,
    then gets 503 and the client retries. Sizes come from the servers' own token counts (llama.cpp
    reports them with each answer; the log shows them as "server cache N reused, M read").
Request bodies are passed on byte for byte, so the servers' prompt caches see exactly what the
client sent. /s/<name>/... (e.g. http://127.0.0.1:18091/s/t4/v1) uses only servers whose name
contains <name>.

A conversation never moves for being long: a subagent on a smaller server than its launch's that
outgrows it gets the server's "exceeds the available context" error, and the client compacts (pi
does), so the other server's caches are left alone. Also: a request whose server closes without
answering (the request never fully arrived) is sent
again once; connections to tailnet servers use 1000-byte segments (QWEN_RELAY_MSS), because some
mobile networks drop full-size packets. One line per request goes to ~/.config/colab-qwen/router.log.

GET /router/launch?server=<name>&client=<pi|claude|codex|opencode|...>: "<launch> <home server> <its
context>"; the subagents of a client other than pi only go to servers at least that large; GET /router/done?launch=<id>
when that client exits. It runs until GET /router/quit (or a reboot); idle, it sends nothing.
GET /router/hello?server=<name>:
"<version> <context> <servers>", the smallest context among the servers (whose name contains
<name>); it re-checks the servers first if the list is older than 30 s. GET /router/status: the state
as JSON. GET /router/quit: stop taking connections, finish what is in flight, exit.
Python 3.8+, standard library only.
"""
import argparse, asyncio, collections, hashlib, json, os, re, secrets, shutil, signal, socket, ssl, subprocess, time, traceback
import urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

VERSION = "11"
PORT = int(os.environ.get("QWEN_ROUTER_PORT", "18091"))
SERVER_PORT = 8091                    # the servers' port on the tailnet (qwen_colab_server.py PORT)
CFG = Path.home() / ".config" / "colab-qwen"
LOG = CFG / "router.log"
STATE = CFG / "router-conversations.json"
LOG_MAX_BYTES = 5 << 20
CONNECT_TIMEOUT = 8                   # seconds before a server counts as not answering
REFRESH_EVERY = 300                   # while requests come in; also when a shortcut starts or a server dies
HELLO_REFRESH = 30                    # a starting shortcut re-checks the servers if the list is older
ACTIVE_WINDOW = 20 * 60               # a conversation counts as active this long after its last request
NEW_SESSION = 24000                   # room a new agent session needs: its first prompt (~13k for pi) and a reply
OWN_CONTEXT = {"pi"}                  # clients whose subagents may run on a smaller server than their session's:
                                      # pi compacts on the server's "exceeds the available context" error; others
                                      # (Claude Code, Codex, opencode) give each subagent the session's context
SUBAGENT_WINDOW = 180                 # a launch's other conversations (subagents): done once quiet this long
AGENT_TOKENS = 2000                   # smaller ones (titles, summaries) don't count as a session on a server
FORGET_AFTER = 6 * 3600               # then its server is forgotten too
QUEUE_MAX = 240                       # longest wait for room on a server
BYTES_PER_TOKEN = 1.75                # prose and code take 3-4 bytes per token, digit-heavy text 1.8
                                      # (measured): estimates err high, so a server is never overfilled
DEFAULT_REPLY = 8192                  # tokens kept free for the reply when the request sets no limit
MAX_REPLY = 16384
MSS = int(os.environ.get("QWEN_RELAY_MSS", "1000"))   # see the docstring; 0: the system's choice
HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
       "host", "content-length", "expect"}


def log(msg):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    with open(LOG, "a") as f:
        f.write(f"{stamp} {msg}\n")


def tls_context():
    ctx = ssl.create_default_context()
    if not ctx.cert_store_stats().get("x509_ca") and os.path.exists("/etc/ssl/cert.pem"):
        ctx.load_verify_locations("/etc/ssl/cert.pem")      # python.org builds on macOS ship no CAs
    return ctx


TLS = tls_context()


# ----------------------------- conversations -------------------------------

def conversation(body):
    """(key, system, prompt tokens, tokens with the reply) of a request body, sizes estimated from its
    length. key identifies the conversation (system prompt plus first message), system the system
    prompt alone (the same for a session before and after it compacts; a subagent's differs); both are
    None for anything that isn't a chat request."""
    reply = DEFAULT_REPLY
    key = system = None
    try:
        j = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        j = None
    if isinstance(j, dict):
        limit = j.get("max_tokens") or j.get("max_completion_tokens") or j.get("max_output_tokens")
        if isinstance(limit, int) and limit > 0:
            reply = min(limit, MAX_REPLY)
        msgs = j.get("messages") if "messages" in j else j.get("input")    # chat/Anthropic, or Responses
        if isinstance(msgs, str):
            msgs = [msgs]
        if isinstance(msgs, list):
            head = [j.get("system"), j.get("instructions")]
            for m in msgs:
                head.append(m)
                if not (isinstance(m, dict) and m.get("role") in ("system", "developer")):
                    break                                   # the first message after the system ones
            if any(h is not None for h in head):
                key = hashlib.sha256(json.dumps(head, sort_keys=True).encode()).hexdigest()[:12]
                sys_part = head[:-1] if head and isinstance(head[-1], dict) and head[-1].get("role") not in (
                    "system", "developer") else head
                system = hashlib.sha256(json.dumps(sys_part, sort_keys=True).encode()).hexdigest()[:12]
    prompt = int(len(body) / BYTES_PER_TOKEN)
    return key, system, prompt, prompt + reply


# ----------------------------- servers -------------------------------------

class Server:
    def __init__(self, name, url, ctx, slots=None):
        self.name, self.url, self.ctx, self.slots = name, url, ctx, slots   # slots: llama.cpp only
        self.healthy = True
        self.inflight = {}                                  # request id -> estimated tokens

    def fits(self, est):
        if self.slots is None or not self.inflight:         # vLLM manages its own memory; alone always fits
            return True
        return len(self.inflight) < self.slots and sum(self.inflight.values()) + est <= self.ctx

    def info(self):
        return {"url": self.url, "context": self.ctx, "slots": self.slots, "healthy": self.healthy,
                "in_flight": len(self.inflight), "in_flight_tokens": sum(self.inflight.values())}


def read_env():
    """COLAB_QWEN_URL and COLAB_QWEN_KEY as they are now (qurl changes the URL while we run): from
    ~/.config/colab-qwen/env, or on Windows from the user's environment in the registry."""
    env = {}
    try:
        for line in (CFG / "env").read_text().splitlines():
            m = re.match(r"export (\w+)='(.*)'$", line.strip())
            if m:
                env[m.group(1)] = m.group(2)
    except OSError:
        pass
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                for name in ("COLAB_QWEN_URL", "COLAB_QWEN_KEY"):
                    try:
                        env[name] = winreg.QueryValueEx(k, name)[0]
                    except OSError:
                        pass
        except OSError:
            pass
    return env


def tailscale_cli():
    for c in (shutil.which("tailscale"), "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
              os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Tailscale", "tailscale.exe")):
        if c and os.path.exists(c):
            return c
    return None


def tailnet_servers(status):
    """(name, url) of each online qwen-* machine in `tailscale status --json` output."""
    found = []
    for peer in (status.get("Peer") or {}).values():
        name = (peer.get("DNSName") or "").split(".")[0]
        if name.startswith("qwen-") and peer.get("Online") and peer.get("TailscaleIPs"):
            found.append((name, f"http://{peer['TailscaleIPs'][0]}:{SERVER_PORT}"))
    return found


def get_json(url, key, path):
    req = urllib.request.Request(url + path, headers={"Authorization": "Bearer " + key,
                                                     "ngrok-skip-browser-warning": "1"})
    with urllib.request.urlopen(req, timeout=10, context=TLS if url.startswith("https") else None) as r:
        return json.load(r)


def probe(name, url, key):
    """A Server for whatever answers at url, or None. Its llama.cpp slots, if any, and a fingerprint
    of what they are doing (to spot one server reachable at two URLs)."""
    try:
        models = get_json(url, key, "/v1/models")
    except Exception:
        return None, None
    m = re.search(r'"(?:n_ctx|max_model_len)":\s*(\d+)', json.dumps(models))
    if not m:
        return None, None
    slots, fp = None, None
    try:
        props = get_json(url, key, "/props")
        slots = int(props.get("total_slots") or 0) or None
        tasks = [s.get("id_task") for s in get_json(url, key, "/slots")]
        if max(t for t in tasks if isinstance(t, int)) >= 20:      # a fresh server's ids say nothing yet
            fp = json.dumps(tasks)
    except Exception:
        pass
    return Server(name, url, int(m.group(1)), slots), fp


def discover():
    """{name: Server} for every server that answers: tailnet first, then the public URL unless it
    is one of those."""
    env = read_env()
    key = env.get("COLAB_QWEN_KEY") or os.environ.get("COLAB_QWEN_KEY", "")
    cands = []
    cli = tailscale_cli()
    if cli:
        try:
            out = subprocess.run([cli, "status", "--json"], capture_output=True, text=True, timeout=15).stdout
            cands = tailnet_servers(json.loads(out))
        except (subprocess.SubprocessError, ValueError, OSError):
            pass
    public = env.get("COLAB_QWEN_URL") or os.environ.get("COLAB_QWEN_URL")
    if public:
        cands.append(("public", public.rstrip("/")))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda c: probe(c[0], c[1], key), cands))
    found, fps = {}, set()
    for (name, _), (srv, fp) in zip(cands, results):
        if srv and not (fp and fp in fps):
            found[name] = srv
            if fp:
                fps.add(fp)
    return found


def host_port(url):
    m = re.fullmatch(r"(https?)://([^/:]+)(?::(\d+))?/?", url)
    tls = m.group(1) == "https"
    return m.group(2), int(m.group(3) or (443 if tls else 80)), tls


# ----------------------------- HTTP ----------------------------------------

class NoAnswer(Exception):
    """The server closed the connection, or it broke, before any of its answer came back."""


class Unreachable(Exception):
    """The server could not be connected to."""



async def read_request(reader, writer):
    """(method, target, headers, body) of the next request, or None if the client closed."""
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, ConnectionError):
        return None
    lines = head.decode("latin-1").split("\r\n")
    method, target, _ = lines[0].split(" ", 2)
    headers = [tuple(x.strip() for x in l.split(":", 1)) for l in lines[1:] if ":" in l]
    h = {k.lower(): v for k, v in headers}
    if h.get("expect", "").lower() == "100-continue":
        writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
    if "chunked" in h.get("transfer-encoding", "").lower():
        body = b""
        while True:
            size = int((await reader.readuntil(b"\r\n")).split(b";")[0], 16)
            if size == 0:
                await reader.readuntil(b"\r\n")
                break
            body += await reader.readexactly(size)
            await reader.readexactly(2)
    else:
        body = await reader.readexactly(int(h.get("content-length") or 0))
    return method, target, headers, body


def reply(writer, status, message, retry_after=None):
    body = json.dumps({"error": {"message": message, "type": "server_error", "code": status}}).encode()
    extra = f"Retry-After: {retry_after}\r\n" if retry_after else ""
    writer.write(f"HTTP/1.1 {status} {'Service Unavailable' if status == 503 else 'Bad Gateway'}\r\n"
                 f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n{extra}"
                 "Connection: close\r\n\r\n".encode() + body)


class Router:
    def __init__(self, discover=discover, state_file=STATE):
        self.discover, self.state_file = discover, state_file
        self.servers = {}                                   # name -> Server
        self.conversations = {}                             # key -> {"server": name, "used": time, ...}
        self.launches = {}                                  # id -> {"server", "ctx", "pin", "main", "used"}
        self.ratios = collections.deque(maxlen=20)          # bytes per token the servers counted lately
        self.changed = asyncio.Condition()
        self.refreshing, self.refreshed = None, 0.0
        self.next_id, self.closing = 0, False
        self.listener = None                                # set by serve(); closed on /router/quit
        self.load_state()

    # --- state ---
    def load_state(self):
        try:
            data = json.loads(self.state_file.read_text())
            if "conversations" not in data:                 # written by router 3 and earlier
                data = {"conversations": data}
            cutoff = time.time() - FORGET_AFTER
            self.conversations = {k: v for k, v in data.get("conversations", {}).items() if v.get("used", 0) > cutoff}
            self.launches = {k: v for k, v in data.get("launches", {}).items() if v.get("seen", 0) > cutoff}
        except (OSError, ValueError, AttributeError):
            self.conversations, self.launches = {}, {}

    def save_state(self):
        try:
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"conversations": self.conversations, "launches": self.launches}))
            os.replace(tmp, self.state_file)
        except OSError:
            pass

    # --- servers ---
    async def refresh(self):
        """Re-read the server list (one refresh at a time; callers share it)."""
        if self.refreshing is None:
            self.refreshing = asyncio.ensure_future(self._refresh())
        try:
            await asyncio.shield(self.refreshing)
        finally:
            if self.refreshing is not None and self.refreshing.done():
                self.refreshing = None

    async def _refresh(self):
        found = await asyncio.get_running_loop().run_in_executor(None, self.discover)
        self.refreshed = time.monotonic()
        async with self.changed:
            for name, new in found.items():
                old = self.servers.get(name)
                if old and old.url == new.url:
                    old.ctx, old.slots = new.ctx, new.slots
                    if not old.healthy:
                        log(f"{name} answers again")
                    old.healthy = True
                else:
                    self.servers[name] = new
                    log(f"server {name} ({new.url}), context {new.ctx}"
                        + (f", {new.slots} slots" if new.slots else ""))
            for name in [n for n in self.servers if n not in found]:
                if not self.servers[name].inflight:
                    log(f"server {name} is gone")
                    del self.servers[name]
                else:
                    self.servers[name].healthy = False
            self.changed.notify_all()

    def recent(self, srv, but=None):
        """Conversations active on srv lately, but not those of a launch that has ended; a launch's other
        conversations (subagents) only while they are in use."""
        now = time.time()
        return [c for k, c in self.conversations.items() if c["server"] == srv.name and k != but
                and c["used"] > now - (SUBAGENT_WINDOW if c.get("launch") and not c.get("main") else ACTIVE_WINDOW)
                and not self.launches.get(c.get("launch"), {}).get("ended")]

    def sessions(self, srv, but=None):
        """Agent-sized conversations active on srv lately (a session, a subagent)."""
        return sum(1 for c in self.recent(srv, but) if c.get("prompt", 0) >= AGENT_TOKENS)

    def launched(self, srv):
        """Client launches running on srv: started or used in the last 20 min, and not ended."""
        cutoff = time.time() - ACTIVE_WINDOW
        return sum(1 for l in self.launches.values() if l["server"] == srv.name and l["used"] > cutoff)

    def occupants(self, srv):
        """Sessions on srv: launches running there (also before their first request), plus other
        agent-sized conversations active there (subagents in use, clients that don't use launches)."""
        return self.launched(srv) + sum(1 for c in self.recent(srv)
                                        if c.get("prompt", 0) >= AGENT_TOKENS and not c.get("main"))

    async def launch(self, pin="", client=""):
        """A home server for a new client launch: first one with room for a new session beside what is
        cached there (no other session loses its cache), then the one with the fewest sessions on it (see
        occupants), then the one with the most free room (its context less what its conversations hold). Its main conversation will run there, and the client is told its exact context.
        Returns (id, Server) or (None, None) if no server answers."""
        if time.monotonic() - self.refreshed > HELLO_REFRESH:
            await self.refresh()
        live = [s for s in self.servers.values() if s.healthy and pin in s.name]
        if not live:
            return None, None
        home = min(live, key=lambda s: (self.load(s) + NEW_SESSION > s.ctx, self.occupants(s),
                                        self.load(s) - s.ctx, s.name))
        lid = secrets.token_hex(4)
        now = time.time()
        self.launches[lid] = {"server": home.name, "ctx": home.ctx, "pin": pin, "main": None, "used": now, "seen": now,
                              "client": client}
        self.save_state()
        log(f"launch {lid} ({client or 'client unknown'}): home {home.name}, context {home.ctx} ("
            + ", ".join(f"{s.name} {self.occupants(s) - (s is home)} sessions {self.load(s) // 1000}k/{s.ctx // 1000}k"
                        for s in live) + ")")
        return lid, home

    def estimate(self, key, size):
        """Prompt tokens of a request of `size` bytes. A known conversation: the server's own count of its
        last turn, plus what was added since at the cautious BYTES_PER_TOKEN. A new one: at the fewest bytes
        per token the servers counted lately, less 20% (never fewer than BYTES_PER_TOKEN)."""
        conv = self.conversations.get(key) if key else None
        if conv and conv.get("real") and size >= conv.get("bytes", 0):
            return conv["real"] + int((size - conv["bytes"]) / BYTES_PER_TOKEN)
        ratio = max(BYTES_PER_TOKEN, 0.8 * min(self.ratios)) if self.ratios else BYTES_PER_TOKEN
        return int(size / ratio)

    def counted(self, key, size, real):
        """The server counted `real` = (prompt tokens, tokens written) for this conversation's request."""
        prompt, wrote = real
        if prompt <= 0:
            return
        if size >= 2000:
            self.ratios.append(size / prompt)
        conv = self.conversations.get(key) if key else None
        if conv:
            conv.update(real=prompt, bytes=size, tokens=prompt + wrote)

    def load(self, srv, but=None):
        """Tokens of the conversations active on srv lately: what its memory is holding for them."""
        return sum(c.get("tokens", 0) for c in self.recent(srv, but))

    def context(self, pin=""):
        ctxs = [s.ctx for s in self.servers.values() if s.healthy and pin in s.name]
        return min(ctxs) if ctxs else 0

    # --- choosing a server ---
    async def take(self, key, est, pin, keyless_get=False, prompt=0, launch=None, system=None, lid=None):
        """Reserve room for this request on a server: (Server, request id), or (None, reason)."""
        deadline = time.monotonic() + QUEUE_MAX
        refreshed = False
        if time.monotonic() - self.refreshed > REFRESH_EVERY and self.refreshing is None:
            asyncio.ensure_future(self.refresh())          # in the background: this request doesn't wait
        async with self.changed:
            while True:
                live = [s for s in self.servers.values() if s.healthy and pin in s.name]
                if not live and not refreshed:
                    self.changed.release()
                    try:
                        await self.refresh()
                    finally:
                        await self.changed.acquire()
                    refreshed = True
                    continue
                if not live:
                    return None, "no server answers" + (f" matching '{pin}'" if pin else "")
                conv = self.conversations.get(key) if key else None
                home = self.servers.get(conv["server"]) if conv else None
                lhome = self.servers.get(launch["server"]) if launch else None
                # the launch's session: its first agent-sized conversation, and later ones with the same
                # system prompt (the session after it compacted); subagents have a system prompt of their own
                main = (launch is not None and not conv and lhome in live and prompt >= AGENT_TOKENS
                        and (launch.get("main") is None or (system and launch.get("system") == system)))
                if keyless_get:                             # e.g. GET /v1/models: its launch's server, or the smallest
                    target = lhome if lhome in live else min(live, key=lambda s: (s.ctx, s.name))
                elif home in live:                          # its cache is there: wait for room, don't move
                    target = home if home.fits(est) else None
                elif main:                                  # a launch's first session: on its home server,
                    target = lhome if lhome.fits(est) else None   # whose exact context the client was told
                    if target:
                        again = launch.get("main") is not None
                        launch.update(main=key, system=system)
                        log(f"{key}: {'the session again (compacted?)' if again else 'main conversation'}"
                            f" of its launch -> {target.name} (its home)")
                else:
                    # never to a server too small for it while a bigger one is up (e.g. pi's compaction
                    # summary: the whole history as text, with a system prompt of its own)
                    big = [s for s in live if s.ctx >= est] or live
                    if launch and launch.get("client") not in OWN_CONTEXT:   # it assumes its home's context
                        big = [s for s in big if s.ctx >= launch.get("ctx", 0)] or ([lhome] if lhome in live else big)
                    room = [s for s in big if s.fits(est)]
                    # first a server where it fits beside what is cached there (so no other conversation
                    # loses its cache), then the one with the fewest sessions on it lately, then the one
                    # whose memory would be least full with it (relative to its size)
                    target = min(room, key=lambda s: (self.load(s, key) + est > s.ctx, self.sessions(s, key),
                                                      (self.load(s, key) + est) / s.ctx,
                                                      len(s.inflight), -s.ctx, s.name), default=None)
                    if target and key:
                        why = ", ".join(f"{s.name} {self.sessions(s, key)} sessions"
                                        f" {self.load(s, key) // 1000}k/{s.ctx // 1000}k" for s in live)
                        if conv:
                            log(f"{key}: moved from {conv['server']} to {target.name}"
                                f" (its server is not answering; {why})")
                        else:
                            log(f"{key}: new conversation -> {target.name} (active load {why})")
                if target:
                    self.next_id += 1
                    target.inflight[self.next_id] = est
                    if key:
                        rec = dict(conv or {}, server=target.name, used=time.time(), prompt=prompt, tokens=est)
                        if lid and not rec.get("launch"):
                            rec["launch"] = lid
                        if main:
                            rec["main"] = True
                        self.conversations[key] = rec
                        if not conv or conv["server"] != target.name:
                            self.save_state()
                    return target, self.next_id
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, f"all servers busy for {QUEUE_MAX} s"
                try:
                    await asyncio.wait_for(self.changed.wait(), min(left, 30))
                except asyncio.TimeoutError:
                    pass

    async def give_back(self, srv, rid, failed=False):
        async with self.changed:
            srv.inflight.pop(rid, None)
            if failed:
                srv.healthy = False
            self.changed.notify_all()

    # --- forwarding ---
    async def open(self, srv):
        host, port, tls = host_port(srv.url)
        try:
            r, w = await asyncio.wait_for(asyncio.open_connection(host, port, ssl=TLS if tls else None,
                                                                  server_hostname=host if tls else None,
                                                                  limit=1 << 20), CONNECT_TIMEOUT)
        except (OSError, asyncio.TimeoutError) as e:
            raise Unreachable(type(e).__name__) from None
        if MSS and not tls:
            try:                                            # after connecting: macOS refuses it before
                w.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, MSS)
            except (AttributeError, OSError):
                pass
        return r, w

    async def send(self, srv, method, path, headers, body, client_r, client_w):
        """Forward one request to srv and stream its answer back. Returns (status, bytes down, how it ended).
        Raises OSError/TimeoutError if srv can't be reached, NoAnswer if it closed without a byte."""
        host, port, tls = host_port(srv.url)
        r, w = await self.open(srv)
        try:
            hostport = host if port in (80, 443) else f"{host}:{port}"
            lines = [f"{method} {path} HTTP/1.1", f"Host: {hostport}"]
            lines += [f"{k}: {v}" for k, v in headers if k.lower() not in HOP]
            if body or method in ("POST", "PUT", "PATCH"):
                lines.append(f"Content-Length: {len(body)}")
            lines.append("Connection: close")
            try:                                            # nothing has reached the client yet: retryable
                w.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
                await w.drain()
                head = await r.readuntil(b"\r\n\r\n")
            except (asyncio.IncompleteReadError, ConnectionError, OSError) as e:
                raise NoAnswer(type(e).__name__) from None
            status_line, *hl = head.decode("latin-1").split("\r\n")
            status = int(status_line.split(" ")[1])
            keep = [l for l in hl if l and l.split(":", 1)[0].strip().lower() not in ("connection", "keep-alive")]
            out = ("\r\n".join([status_line] + keep + ["Connection: close"]) + "\r\n\r\n").encode("latin-1")
            client_w.write(out)
            down, tail = 0, b""
            gone = asyncio.ensure_future(client_r.read(1))    # the client hanging up (e.g. Esc in pi)
            try:                                            # from here on, never retried: the client has part of it
                while True:
                    chunk = asyncio.ensure_future(r.read(65536))
                    await asyncio.wait({chunk, gone}, return_when=asyncio.FIRST_COMPLETED)
                    if not chunk.done():
                        chunk.cancel()
                        return status, down, "closed by client", None
                    data = chunk.result()
                    if not data:
                        cached = re.findall(rb'"cache_n":\s*(\d+)', tail)
                        read = re.findall(rb'"prompt_n":\s*(\d+)', tail)
                        wrote = re.findall(rb'"predicted_n":\s*(\d+)', tail)
                        how, real = "done", None
                        if cached and read:                 # what the server reused vs had to read
                            how += f", server cache {int(cached[-1])} reused, {int(read[-1])} read"
                            real = (int(cached[-1]) + int(read[-1]), int(wrote[-1]) if wrote else 0)
                        return status, down, how, real
                    down += len(data)
                    tail = (tail + data)[-4096:]
                    client_w.write(data)
                    await client_w.drain()
            except (ConnectionError, OSError) as e:
                return status, down, f"connection lost ({type(e).__name__})", None
            finally:
                gone.cancel()
        finally:
            w.close()

    async def handle(self, client_r, client_w):
        t0 = time.monotonic()
        try:
            req = await read_request(client_r, client_w)
            if req is None:
                return
            method, target, headers, body = req
            path = urllib.parse.urlsplit(target).path
            if path.startswith("/router/"):
                await self.control(path, target, client_w)
                return
            pin, launch, lid = "", None, None
            m = re.match(r"/l/([0-9a-f]+)(/.*)$", target)        # a launch: see launch()
            if m:
                lid, target = m.group(1), m.group(2)
                launch = self.launches.get(lid)
                if launch:
                    pin = launch.get("pin", "")
                    launch["seen"] = time.time()
                    if not launch.get("ended"):
                        launch["used"] = launch["seen"]
            m = re.match(r"/s/([^/]+)(/.*)$", target)
            if m:
                pin, target = urllib.parse.unquote(m.group(1)), m.group(2)
            key, system, prompt, est = conversation(body) if body else (None, None, 0, 0)
            if key:                                          # sizes from the servers' own counts
                prompt, est = self.estimate(key, len(body)), est - prompt + self.estimate(key, len(body))
            first = target.split("?")[0]
            for attempt in range(3):
                t_wait = time.monotonic()
                srv, rid = await self.take(key, est, pin, keyless_get=(method == "GET" and not key), prompt=prompt,
                                           launch=launch, system=system, lid=lid)
                if srv is None:
                    log(f"{key or '-'} {method} {first}: {rid}")
                    reply(client_w, 503, f"qwen-router: {rid}", retry_after=10)
                    return
                waited = time.monotonic() - t_wait
                failed = False
                try:
                    status, down, how, real = await self.send(srv, method, target, headers, body, client_r, client_w)
                    if real:
                        self.counted(key, len(body), real)
                    log(f"{key or '-'} {method} {first} -> {srv.name} | ~{est} tok, waited {waited:.1f} s,"
                        f" {len(body)} B up, {down} B down, {time.monotonic() - t0:.1f} s, {status}, {how}")
                    return
                except Unreachable as e:
                    failed = True                           # its conversations move to another server
                    log(f"{srv.name} ({srv.url}) not answering ({e}); looking again")
                    asyncio.ensure_future(self.refresh())
                except NoAnswer as e:                       # e.g. the request never fully arrived
                    log(f"{key or '-'} {method} {first} -> {srv.name}: closed without an answer ({e})"
                        f" after {time.monotonic() - t_wait:.1f} s; sending it again")
                finally:
                    await self.give_back(srv, rid, failed)
            reply(client_w, 502, "qwen-router: the server did not answer", retry_after=5)
        except Exception:
            log("request failed:\n" + traceback.format_exc())
        finally:
            try:
                client_w.close()
            except Exception:
                pass

    async def control(self, path, target, w):
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(target).query)
        if path == "/router/hello":
            if time.monotonic() - self.refreshed > HELLO_REFRESH:   # a new launch: pick up servers started since
                await self.refresh()
            pin = (q.get("server") or [""])[0]
            names = ",".join(n for n, s in self.servers.items() if s.healthy and pin in n) or "-"
            body = f"{VERSION} {self.context(pin)} {names}\n".encode()
        elif path == "/router/launch":
            lid, home = await self.launch((q.get("server") or [""])[0], (q.get("client") or [""])[0])
            body = (f"{lid} {home.name} {home.ctx}\n" if lid else "- - 0\n").encode()
        elif path == "/router/done":
            for lid in q.get("launch", []):
                if lid in self.launches:
                    self.launches[lid].update(ended=True, used=0)   # its server is free for the next launch
                    log(f"launch {lid} ended")
            body = b"ok\n"
        elif path == "/router/status":
            body = json.dumps({"version": VERSION, "servers": {n: s.info() for n, s in self.servers.items()},
                               "launches": self.launches, "conversations": self.conversations},
                              indent=1).encode()
        elif path == "/router/quit":
            self.closing = True
            self.save_state()                               # the next router starts from it; we don't write again
            if self.listener and self.listener.is_serving():
                self.listener.close()                       # frees the port for the next router at once
                log("asked to quit; finishing requests in flight")
            body = b"bye\n"
        else:
            reply(w, 502, "unknown router path")
            return
        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n"
                b"Connection: close\r\n\r\n" % len(body) + body)
        await w.drain()


# ----------------------------- lifetime ------------------------------------

async def serve(port):
    router = Router()
    try:
        server = await asyncio.start_server(router.handle, "127.0.0.1", port, limit=1 << 20)
    except OSError as e:
        log(f"port {port} is taken ({e}); another router is running")
        return
    router.listener = server
    log(f"router {VERSION} listening on 127.0.0.1:{port} (pid {os.getpid()}),"
        f" segments to tailnet servers up to {MSS or 'system'} B")
    await router.refresh()
    saved = time.monotonic()
    while True:                       # runs until /router/quit or a reboot; idle, it does nothing
        await asyncio.sleep(1)
        if router.closing:
            if not any(s.inflight for s in router.servers.values()):
                break
        elif time.monotonic() - saved > 60:
            saved = time.monotonic()
            router.save_state()
    log("stopped")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    for sig in ("SIGINT", "SIGHUP"):                        # Ctrl+C and closed terminals are for the clients
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), signal.SIG_IGN)
    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except OSError:
            pass
    CFG.mkdir(parents=True, exist_ok=True)
    if LOG.exists() and LOG.stat().st_size > LOG_MAX_BYTES:
        os.replace(LOG, LOG.with_name(LOG.name + ".1"))
    try:
        asyncio.run(serve(args.port))
    except Exception:
        log("crashed:\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()

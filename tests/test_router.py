"""clients/qwen-router.py: conversations stay on their server, new ones go to the idle server, a server
never gets more than fits, a dead server's conversations move, bodies pass through byte for byte.

Run: pip install pytest && pytest
"""
import asyncio
import importlib.util
import json
import os
import socket
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "clients" / "qwen-router.py"
spec = importlib.util.spec_from_file_location("qwen_router", SCRIPT)
router = importlib.util.module_from_spec(spec)
spec.loader.exec_module(router)


@pytest.fixture(autouse=True)
def quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "LOG", tmp_path / "router.log")
    monkeypatch.setattr(router, "CONNECT_TIMEOUT", 2)
    monkeypatch.setattr(router, "QUEUE_MAX", 5)
    return tmp_path / "router.log"


def chat(first, *later, system="You are pi.", max_tokens=None):
    """An OpenAI-style chat body: system prompt, first user message, then later turns."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": first}]
    msgs += [{"role": "assistant" if i % 2 == 0 else "user", "content": t} for i, t in enumerate(later)]
    body = {"model": "qwen3.8-27b", "messages": msgs, "stream": True}
    if max_tokens:
        body["max_tokens"] = max_tokens
    return json.dumps(body).encode()


# ----------------------------- conversation keys ----------------------------

def test_every_turn_of_a_conversation_has_the_same_key():
    k1, _, _ = router.conversation(chat("fix the bug"))
    k2, _, _ = router.conversation(chat("fix the bug", "done", "now add a test"))
    assert k1 and k1 == k2


def test_other_conversations_and_subagents_have_other_keys():
    main, _, _ = router.conversation(chat("fix the bug"))
    sub, _, _ = router.conversation(chat("search the repo for X"))
    other_agent, _, _ = router.conversation(chat("fix the bug", system="You are a reviewer."))
    assert len({main, sub, other_agent}) == 3


def test_anthropic_and_responses_requests_have_keys():
    a1 = json.dumps({"system": "s", "messages": [{"role": "user", "content": "hi"}]}).encode()
    a2 = json.dumps({"system": "s", "messages": [{"role": "user", "content": "hi"},
                                                 {"role": "assistant", "content": "yo"}]}).encode()
    r1 = json.dumps({"instructions": "s", "input": [{"role": "user", "content": "hi"}]}).encode()
    assert router.conversation(a1)[0] == router.conversation(a2)[0]
    assert router.conversation(r1)[0]


def test_non_chat_bodies_have_no_key_and_the_reply_limit_counts():
    assert router.conversation(b"not json")[0] is None
    _, prompt, est = router.conversation(chat("hi", max_tokens=1000))
    assert est == prompt + 1000
    _, prompt, est = router.conversation(chat("hi"))
    assert est == prompt + router.DEFAULT_REPLY


def test_tailnet_servers_lists_online_qwen_machines():
    status = {"Peer": {
        "a": {"DNSName": "qwen-colab-t4.tail1.ts.net.", "Online": True, "TailscaleIPs": ["100.1.1.1"]},
        "b": {"DNSName": "qwen-colab-t4-1.tail1.ts.net.", "Online": False, "TailscaleIPs": ["100.1.1.2"]},
        "c": {"DNSName": "macbook.tail1.ts.net.", "Online": True, "TailscaleIPs": ["100.1.1.3"]}}}
    assert router.tailnet_servers(status) == [("qwen-colab-t4", "http://100.1.1.1:8091")]


# ----------------------------- with fake servers ----------------------------

class FakeServer:
    """Answers each request after `delay` s; records (start, end, body). `drop` requests are closed
    without an answer first."""
    def __init__(self, name, delay=0.0, drop=0):
        self.name, self.delay, self.drop, self.seen = name, delay, drop, []

    async def start(self):
        self.srv = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.srv.sockets[0].getsockname()[1]}"
        return self

    async def handle(self, r, w):
        head = await r.readuntil(b"\r\n\r\n")
        n = int([l for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0].split(b":")[1])
        body = await r.readexactly(n)
        if self.drop:
            self.drop -= 1
            w.close()
            return
        t0 = time.monotonic()
        await asyncio.sleep(self.delay)
        self.seen.append((t0, time.monotonic(), body))
        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: keep-alive\r\n\r\nfrom " + self.name.encode())
        await w.drain()
        w.close()


async def ask(port, body, path="/v1/chat/completions"):
    r, w = await asyncio.open_connection("127.0.0.1", port)
    w.write(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    await w.drain()
    data = await asyncio.wait_for(r.read(), 20)
    w.close()
    return data


async def start_router(tmp_path, *servers):
    """A router over these (name, url, context, slots) servers, listening on a free port."""
    table = {name: (url, ctx, slots) for name, url, ctx, slots in servers}
    rt = router.Router(discover=lambda: {n: router.Server(n, u, c, s) for n, (u, c, s) in table.items()},
                       state_file=tmp_path / "conv.json")
    front = await asyncio.start_server(rt.handle, "127.0.0.1", 0)
    return rt, front, front.sockets[0].getsockname()[1], table


def test_a_conversation_stays_and_a_subagent_goes_to_the_idle_server(tmp_path, quiet):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-kaggle", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        big = "x" * 30000                                  # an agent-sized prompt
        assert (await ask(port, chat(big))).endswith(b"from kaggle")          # larger context first
        assert (await ask(port, chat("search for X " + big))).endswith(b"from colab")   # subagent: idle one
        assert (await ask(port, chat(big, "ok", "next"))).endswith(b"from kaggle")      # back to its cache
        assert (await ask(port, chat("search for X " + big, "found"))).endswith(b"from colab")
        front.close()
    asyncio.run(run())
    assert quiet.read_text().count("new conversation") == 2


def test_bodies_and_paths_pass_through_unchanged(tmp_path):
    async def run():
        s = await FakeServer("a").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-a", s.url, 49152, 2))
        body = chat("héllo ünïcode", max_tokens=100)
        reply = await ask(port, body)
        assert reply.startswith(b"HTTP/1.1 200 OK") and b"Connection: close" in reply
        assert b"keep-alive" not in reply
        assert s.seen[0][2] == body
        front.close()
    asyncio.run(run())


def test_requests_that_would_overflow_a_server_wait_their_turn(tmp_path):
    async def run():
        s = await FakeServer("t4", delay=0.5).start()
        # 10000-token pool: two requests of ~6000 tokens each don't fit together
        rt, front, port, _ = await start_router(tmp_path, ("qwen-t4", s.url, 10000, 2))
        await asyncio.gather(ask(port, chat("one", max_tokens=6000)), ask(port, chat("two", max_tokens=6000)))
        (s1, e1, _), (s2, e2, _) = sorted(s.seen)
        assert s2 >= e1 - 0.01                             # the second started after the first ended
        front.close()
    asyncio.run(run())


def test_requests_that_fit_together_run_together(tmp_path):
    async def run():
        s = await FakeServer("t4", delay=0.5).start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-t4", s.url, 49152, 2))
        await asyncio.gather(ask(port, chat("one", max_tokens=1000)), ask(port, chat("two", max_tokens=1000)))
        (s1, e1, _), (s2, e2, _) = sorted(s.seen)
        assert s2 < e1                                     # overlapping
        front.close()
    asyncio.run(run())


def test_a_busy_server_answers_503_after_the_queue_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "QUEUE_MAX", 0.3)
    async def run():
        s = await FakeServer("t4", delay=1.5).start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-t4", s.url, 10000, 2))
        first = asyncio.ensure_future(ask(port, chat("one", max_tokens=6000)))
        await asyncio.sleep(0.1)
        second = await ask(port, chat("two", max_tokens=6000))
        assert second.startswith(b"HTTP/1.1 503") and b"Retry-After" in second
        await first
        front.close()
    asyncio.run(run())


def test_a_conversation_moves_when_its_server_dies(tmp_path, quiet):
    async def run():
        a, b = await FakeServer("a").start(), await FakeServer("b").start()
        rt, front, port, table = await start_router(tmp_path, ("qwen-a", a.url, 131072, 2),
                                                    ("qwen-b", b.url, 49152, 2))
        assert (await ask(port, chat("task"))).endswith(b"from a")
        a.srv.close(); await a.srv.wait_closed()           # server a dies
        del table["qwen-a"]
        assert (await ask(port, chat("task", "ok", "more"))).endswith(b"from b")
        assert (await ask(port, chat("task", "ok", "more", "x", "y"))).endswith(b"from b")   # and stays
        front.close()
    asyncio.run(run())
    assert "moved from qwen-a to qwen-b" in quiet.read_text()


def test_a_request_closed_without_an_answer_is_sent_again(tmp_path, quiet):
    async def run():
        s = await FakeServer("a", drop=1).start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-a", s.url, 49152, 2))
        assert (await ask(port, chat("hi"))).endswith(b"from a")
        front.close()
    asyncio.run(run())
    assert "closed without an answer" in quiet.read_text()


def test_no_server_gives_503(tmp_path):
    async def run():
        rt, front, port, _ = await start_router(tmp_path)
        assert (await ask(port, chat("hi"))).startswith(b"HTTP/1.1 503")
        front.close()
    asyncio.run(run())


def test_hello_reports_the_smallest_context_and_pinning_works(tmp_path):
    async def run():
        a, b = await FakeServer("a").start(), await FakeServer("b").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-kaggle", a.url, 131072, 2),
                                                ("qwen-colab-t4", b.url, 49152, 2))
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"GET /router/hello HTTP/1.1\r\nHost: x\r\n\r\n"); await w.drain()
        hello = (await r.read()).split(b"\r\n\r\n")[1].split()
        assert hello[:2] == [router.VERSION.encode(), b"49152"]
        assert rt.context("kaggle") == 131072
        assert (await ask(port, chat("a"), path="/s/t4/v1/chat/completions")).endswith(b"from b")
        front.close()
    asyncio.run(run())


def test_conversations_survive_a_router_restart(tmp_path):
    async def run():
        a, b = await FakeServer("a").start(), await FakeServer("b").start()
        servers = (("qwen-a", a.url, 131072, 2), ("qwen-b", b.url, 49152, 2))
        rt, front, port, _ = await start_router(tmp_path, *servers)
        big = "x" * 30000
        await ask(port, chat(big)); await ask(port, chat("sub " + big))      # one on each
        front.close()
        rt2, front2, port2, _ = await start_router(tmp_path, *servers)     # same state file
        assert (await ask(port2, chat("sub " + big, "next"))).endswith(b"from b")
        front2.close()
    asyncio.run(run())


@pytest.mark.skipif(os.name == "nt", reason="Windows doesn't allow setting the segment size")
def test_connections_to_tailnet_servers_use_small_segments(tmp_path):
    async def run():
        s = await FakeServer("a").start()
        rt = router.Router(discover=lambda: {}, state_file=tmp_path / "c.json")
        _, w = await rt.open(router.Server("qwen-a", s.url, 49152))
        mss = w.get_extra_info("socket").getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG)
        w.close()
        return mss
    assert asyncio.run(run()) == router.MSS


def test_a_conversation_stays_on_its_server_even_when_another_is_idle(tmp_path):
    async def run():
        a, b = await FakeServer("a").start(), await FakeServer("b").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-a", a.url, 49152, 2), ("qwen-b", b.url, 49152, 2))
        key = router.conversation(chat("task"))[0]
        now = time.time()
        rt.conversations = {key: {"server": "qwen-a", "used": now, "prompt": 9000, "tokens": 17000},
                            "x": {"server": "qwen-a", "used": now, "prompt": 9000, "tokens": 17000},
                            "y": {"server": "qwen-a", "used": now, "prompt": 9000, "tokens": 17000}}
        # qwen-b is idle and qwen-a has two other sessions: a new conversation would go to b
        assert (await ask(port, chat("brand new " + "x" * 9000))).endswith(b"from b")
        assert (await ask(port, chat("task", "ok", "go on"))).endswith(b"from a")    # its cache is on a
        front.close()
    asyncio.run(run())


def test_servers_are_not_rechecked_on_every_request(tmp_path):
    calls = []
    async def run():
        s = await FakeServer("a").start()
        def discover():
            calls.append(1)
            return {"qwen-a": router.Server("qwen-a", s.url, 49152, 2)}
        rt = router.Router(discover=discover, state_file=tmp_path / "c.json")
        front = await asyncio.start_server(rt.handle, "127.0.0.1", 0)
        port = front.sockets[0].getsockname()[1]
        for i in range(5):
            await ask(port, chat(f"q{i}"))
        front.close()
    asyncio.run(run())
    assert len(calls) == 1                                 # once at the start; idle or busy, not per request

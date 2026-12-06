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
    k1, _, _, _ = router.conversation(chat("fix the bug"))
    k2, _, _, _ = router.conversation(chat("fix the bug", "done", "now add a test"))
    assert k1 and k1 == k2


def test_other_conversations_and_subagents_have_other_keys():
    main, _, _, _ = router.conversation(chat("fix the bug"))
    sub, _, _, _ = router.conversation(chat("search the repo for X"))
    other_agent, _, _, _ = router.conversation(chat("fix the bug", system="You are a reviewer."))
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
    _, _, prompt, est = router.conversation(chat("hi", max_tokens=1000))
    assert est == prompt + 1000
    _, _, prompt, est = router.conversation(chat("hi"))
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


async def get(port, path):
    r, w = await asyncio.open_connection("127.0.0.1", port)
    w.write(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode()); await w.drain()
    data = await r.read()
    w.close()
    return data.split(b"\r\n\r\n", 1)[1].decode().split()


class TooLong(FakeServer):
    """A llama.cpp server whose context is too small for every request."""
    async def handle(self, r, w):
        head = await r.readuntil(b"\r\n\r\n")
        n = int([l for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0].split(b":")[1])
        self.seen.append((0, 0, await r.readexactly(n)))
        err = b'{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error"}}'
        w.write(b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(err) + err)
        await w.drain()
        w.close()


def test_launches_get_homes_with_their_exact_context(tmp_path, quiet):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        big = "x" * 30000
        l1, home1, ctx1 = await get(port, "/router/launch")
        assert (home1, ctx1) == ("public", "131072")                       # 1st session: the bigger one
        l2, home2, ctx2 = await get(port, "/router/launch")
        assert (home2, ctx2) == ("qwen-colab-t4", "49152")                 # 2nd: the free one, told 49k
        assert (await ask(port, chat("main 1 " + big), f"/l/{l1}/v1/chat/completions")).endswith(b"from kaggle")
        assert (await ask(port, chat("main 2 " + big), f"/l/{l2}/v1/chat/completions")).endswith(b"from colab")
        assert (await ask(port, chat("main 1 " + big, "ok", "next"), f"/l/{l1}/v1/chat/completions")).endswith(b"from kaggle")
        front.close()
    asyncio.run(run())
    assert quiet.read_text().count("main conversation of its launch") == 2


def test_a_subagent_goes_to_the_idle_server_and_an_ended_launch_frees_its_home(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        big = "x" * 30000
        l1, home1, _ = await get(port, "/router/launch?client=pi")
        assert (await ask(port, chat("main " + big), f"/l/{l1}/v1/chat/completions")).endswith(b"from kaggle")
        # a subagent of that launch: it was told 131k, so it stays on Kaggle though the T4 is idle
        assert (await ask(port, chat("subagent task " + big, system="You are pi. You are a delegated agent."),
                          f"/l/{l1}/v1/chat/completions")).endswith(b"from kaggle")
        await get(port, f"/router/done?launch={l1}")
        l2, home2, _ = await get(port, "/router/launch")
        assert home2 == "public"                                           # kaggle's launch ended
        front.close()
    asyncio.run(run())


def test_a_conversation_too_long_for_its_server_stays_and_gets_the_error(tmp_path):
    async def run():
        small, big = await TooLong("t4").start(), await FakeServer("kaggle").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-colab-t4", small.url, 49152, 2),
                                                ("public", big.url, 131072, 2))
        key = router.conversation(chat("task"))[0]
        rt.conversations[key] = {"server": "qwen-colab-t4", "used": time.time(), "prompt": 9000, "tokens": 17000}
        answer = await ask(port, chat("task", "ok", "more"))
        assert answer.startswith(b"HTTP/1.1 400") and b"exceeds the available context size" in answer
        assert rt.conversations[key]["server"] == "qwen-colab-t4"         # the client compacts; no move
        assert big.seen == []                                              # kaggle's caches left alone
        front.close()
    asyncio.run(run())


def test_too_long_for_every_server_returns_the_error(tmp_path):
    async def run():
        small = await TooLong("t4").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-colab-t4", small.url, 49152, 2))
        answer = await ask(port, chat("task"))
        assert answer.startswith(b"HTTP/1.1 400") and b"exceeds the available context size" in answer
        front.close()
    asyncio.run(run())


def test_conversations_from_an_older_router_are_kept(tmp_path):
    (tmp_path / "conv.json").write_text(json.dumps({"abc": {"server": "qwen-a", "used": time.time()}}))
    async def run():
        return router.Router(discover=lambda: {}, state_file=tmp_path / "conv.json").conversations
    assert "abc" in asyncio.run(run())


def test_the_session_stays_home_after_it_compacts_while_subagents_go_to_the_free_server(tmp_path, quiet):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        big = "x" * 30000
        lid, home, _ = await get(port, "/router/launch?client=pi")
        url = f"/l/{lid}/v1/chat/completions"
        assert (await ask(port, chat("main " + big), url)).endswith(b"from kaggle")
        # pi compacted: same system prompt, a summary as the first message -> still home, though colab is idle
        assert (await ask(port, chat("Summary of the conversation so far: ... " + big), url)).endswith(b"from kaggle")
        # a subagent: its own system prompt, a new conversation; told 131k, so not the 49k T4
        assert (await ask(port, chat("subtask " + big, system="You are pi. You are a delegated agent."), url)).endswith(b"from kaggle")
        front.close()
    asyncio.run(run())
    assert "the session again (compacted?)" in quiet.read_text()


def test_the_log_shows_the_servers_cache_numbers(tmp_path, quiet):
    class Timings(FakeServer):
        async def handle(self, r, w):
            head = await r.readuntil(b"\r\n\r\n")
            n = int([l for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0].split(b":")[1])
            await r.readexactly(n)
            w.write(b'HTTP/1.1 200 OK\r\n\r\ndata: {"choices":[],"timings":{"cache_n":29876,"prompt_n":29}}\n\n')
            await w.drain(); w.close()
    async def run():
        s = await Timings("a").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-a", s.url, 49152, 2))
        await ask(port, chat("hi"))
        front.close()
    asyncio.run(run())
    assert "server cache 29876 reused, 29 read" in quiet.read_text()


class Counting(FakeServer):
    """Like FakeServer, and ends its answer with llama.cpp's timings: the prompt counted at 4 bytes/token."""
    async def handle(self, r, w):
        head = await r.readuntil(b"\r\n\r\n")
        n = int([l for l in head.split(b"\r\n") if l.lower().startswith(b"content-length")][0].split(b":")[1])
        body = await r.readexactly(n)
        t0 = time.monotonic()
        await asyncio.sleep(self.delay)
        self.seen.append((t0, time.monotonic(), body))
        w.write(b'HTTP/1.1 200 OK\r\n\r\ndata: {"timings":{"cache_n":%d,"prompt_n":10,"predicted_n":300}}\n\n'
                % (len(body) // 4 - 10))
        await w.drain()
        w.close()


def test_sizes_come_from_the_servers_own_counts_so_two_sessions_share_a_server(tmp_path, quiet):
    async def run():
        t4 = await Counting("t4", delay=0.5).start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-colab-t4", t4.url, 49152, 2))
        a, b = "a" * 60000, "b" * 60000      # 34k tokens each at 1.75 bytes/token: never together
        await ask(port, chat(a)); await ask(port, chat(b))
        assert t4.seen[1][0] >= t4.seen[0][1]                                # first turns: one at a time
        t4.seen.clear()
        await asyncio.gather(ask(port, chat(a, "ok", "next")), ask(port, chat(b, "ok", "next")))
        (s1, e1, _), (s2, e2, _) = sorted(t4.seen)
        assert s2 < e1                                                       # counted 15k each: together
        front.close()
    asyncio.run(run())


def test_a_new_conversation_is_sized_by_what_the_servers_counted_lately(tmp_path):
    async def run():
        t4 = await Counting("t4").start()
        rt, front, port, _ = await start_router(tmp_path, ("qwen-colab-t4", t4.url, 49152, 2))
        await ask(port, chat("a" * 40000))
        return rt
    rt = asyncio.run(run())
    assert 9990 <= rt.estimate(None, 32000) <= 10000                         # 4 bytes/token less 20%: 3.2


def test_an_ended_launch_does_not_keep_its_server_busy(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        big = "x" * 30000
        await ask(port, chat("an older session, not a launch " + big))      # on kaggle
        l1, home1, _ = await get(port, "/router/launch")
        assert home1 == "qwen-colab-t4"
        await ask(port, chat("main " + big), f"/l/{l1}/v1/chat/completions")
        await get(port, f"/router/done?launch={l1}")
        l2, home2, _ = await get(port, "/router/launch")
        assert home2 == "qwen-colab-t4"                                      # free again, though kaggle is bigger
        front.close()
    asyncio.run(run())


def test_a_finished_subagent_stops_counting_and_a_new_session_goes_where_there_is_room(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        now = time.time()
        rt.conversations.update({   # one session on each; kaggle's also ran two subagents 5 min ago
            "s1": {"server": "qwen-colab-t4", "used": now, "prompt": 30000, "tokens": 38000, "launch": "bb", "main": True},
            "s2": {"server": "public", "used": now, "prompt": 13000, "tokens": 21000, "launch": "aa", "main": True},
            "l1": {"server": "public", "used": now - 300, "prompt": 3000, "tokens": 11000, "launch": "aa"},
            "l2": {"server": "public", "used": now - 300, "prompt": 3000, "tokens": 11000, "launch": "aa"}})
        for lid, srv in (("aa", "public"), ("bb", "qwen-colab-t4")):
            rt.launches[lid] = {"server": srv, "ctx": 0, "pin": "", "main": None, "used": now, "seen": now}
        _, home, ctx = await get(port, "/router/launch")
        assert (home, ctx) == ("public", "131072")       # 110k free there, 11k on the T4
        front.close()
    asyncio.run(run())


def test_a_new_session_avoids_a_server_filled_by_an_older_client(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        rt.conversations["old"] = {"server": "qwen-colab-t4", "used": time.time(), "prompt": 30000, "tokens": 45000}
        homes = [(await get(port, "/router/launch"))[1] for _ in range(2)]
        assert homes == ["public", "public"]             # the T4 is nearly full; kaggle has room for both
        front.close()
    asyncio.run(run())


def test_a_subagent_never_pushes_a_sessions_cache_out_when_another_server_has_room(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        now = time.time()   # the T4 holds one 40k session; kaggle two smaller ones (more sessions, more room)
        rt.conversations.update({
            "t4": {"server": "qwen-colab-t4", "used": now, "prompt": 38000, "tokens": 40000},
            "k1": {"server": "public", "used": now, "prompt": 20000, "tokens": 22000},
            "k2": {"server": "public", "used": now, "prompt": 20000, "tokens": 22000}})
        assert (await ask(port, chat("subtask " + "x" * 9000))).endswith(b"from kaggle")
        front.close()
    asyncio.run(run())


def test_a_new_session_goes_to_the_server_with_fewest_sessions_before_room(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        now = time.time()   # one 33k session on the T4 (no room for another); two on kaggle, with room
        rt.conversations.update({
            "t4": {"server": "qwen-colab-t4", "used": now, "prompt": 30000, "tokens": 33000},
            "k1": {"server": "public", "used": now, "prompt": 20000, "tokens": 22000},
            "k2": {"server": "public", "used": now, "prompt": 20000, "tokens": 22000}})
        assert (await get(port, "/router/launch"))[1] == "qwen-colab-t4"   # fewest sessions wins
        # with equal sessions, the one with room for a new session wins
        rt.conversations.pop("k2"); rt.launches.clear()   # 1 session each
        assert (await get(port, "/router/launch"))[1] == "public"
        front.close()
    asyncio.run(run())


def test_a_compaction_summary_never_goes_to_a_server_too_small(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        lid, home, _ = await get(port, "/router/launch")
        url = f"/l/{lid}/v1/chat/completions"
        assert (await ask(port, chat("main " + "x" * 30000), url)).endswith(b"from kaggle")
        summary = chat("<conversation>" + "y" * 200000, system="You are a context summarization assistant.")
        assert (await ask(port, summary, url)).endswith(b"from kaggle")    # 114k: not the idle 49k T4
        # without a launch, a request too big for the T4 still never goes there
        assert (await ask(port, chat("z" * 120000))).endswith(b"from kaggle")
        front.close()
    asyncio.run(run())


def test_any_number_of_servers(tmp_path):
    async def run():
        fakes = [await FakeServer(f"s{i}").start() for i in range(3)]
        rt, front, port, _ = await start_router(tmp_path, ("public", fakes[0].url, 131072, 2),
                                                ("qwen-colab-t4", fakes[1].url, 49152, 2),
                                                ("qwen-colab-t4-1", fakes[2].url, 49152, 2))
        homes = [(await get(port, "/router/launch"))[1] for _ in range(3)]
        assert homes == ["public", "qwen-colab-t4", "qwen-colab-t4-1"]     # one session each
        assert (await get(port, "/router/launch"))[1] == "public"          # 4th: the one with most room
        front.close()
    asyncio.run(run())


def test_subagents_only_go_to_servers_as_large_as_their_sessions_home(tmp_path):
    async def run():
        kaggle, colab = await FakeServer("kaggle").start(), await FakeServer("colab").start()
        rt, front, port, _ = await start_router(tmp_path, ("public", kaggle.url, 131072, 2),
                                                ("qwen-colab-t4", colab.url, 49152, 2))
        big, sub = "x" * 30000, "subtask " + "y" * 9000
        l1, h1, _ = await get(port, "/router/launch?client=pi")
        l2, h2, _ = await get(port, "/router/launch?client=claude")
        assert (h1, h2) == ("public", "qwen-colab-t4")
        await ask(port, chat("pi main " + big), f"/l/{l1}/v1/chat/completions")
        await ask(port, chat("claude main " + big), f"/l/{l2}/v1/chat/completions")
        # the Kaggle session's subagent stays on Kaggle (it was told 131k), though the T4 is idle
        assert (await ask(port, chat(sub, system="pi subagent"), f"/l/{l1}/v1/chat/completions")).endswith(b"from kaggle")
        # the T4 session's subagent may go to the larger Kaggle: here the T4 has no room beside its session
        rt.conversations[router.conversation(chat("claude main " + big))[0]]["tokens"] = 45000
        assert (await ask(port, chat(sub, system="claude subagent"), f"/l/{l2}/v1/chat/completions")).endswith(b"from kaggle")
        front.close()
    asyncio.run(run())

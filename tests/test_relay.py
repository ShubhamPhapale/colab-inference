"""clients/qwen-relay.py: passes bytes through, moves to another server only when its own stops answering.

Run: pip install pytest && pytest
"""
import asyncio
import importlib.util
import os
import socket
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "clients" / "qwen-relay.py"
spec = importlib.util.spec_from_file_location("qwen_relay", SCRIPT)
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)

REQUEST = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\nhi"


@pytest.fixture(autouse=True)
def log_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "LOG", tmp_path / "relay.log")
    monkeypatch.setattr(relay, "CONNECT_TIMEOUT", 2)
    return tmp_path / "relay.log"


def free_port():
    """A port nothing listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def fake_server(reply):
    """A server that reads one request and answers `reply`, then closes."""
    async def handle(r, w):
        await r.read(len(REQUEST))
        w.write(reply)
        await w.drain()
        w.close()
    srv = await asyncio.start_server(handle, "127.0.0.1", 0)
    return srv, f"http://127.0.0.1:{srv.sockets[0].getsockname()[1]}"


async def through(rel):
    """Send REQUEST through the relay; return what comes back."""
    front = await asyncio.start_server(rel.handle, "127.0.0.1", 0)
    r, w = await asyncio.open_connection("127.0.0.1", front.sockets[0].getsockname()[1])
    w.write(REQUEST)
    await w.drain()
    data = await asyncio.wait_for(r.read(), 10)
    w.close()
    front.close()
    await asyncio.sleep(0.05)                      # let the relay write its log line
    return data


def test_passes_bytes_through_and_logs_the_request(log_in_tmp):
    async def run():
        srv, url = await fake_server(b"HTTP/1.1 200 OK\r\n\r\nok")
        rel = relay.Relay(url, "qwen-a", find=lambda dead: pytest.fail("must not look for another server"))
        assert await through(rel) == b"HTTP/1.1 200 OK\r\n\r\nok"
        srv.close()
    asyncio.run(run())
    line = log_in_tmp.read_text()
    assert "qwen-a :" in line and ": POST /v1/chat/completions HTTP/1.1" in line and "closed by server" in line


def test_moves_to_another_server_when_its_own_is_gone(log_in_tmp):
    async def run():
        srv, url = await fake_server(b"from b")
        dead = f"http://127.0.0.1:{free_port()}"
        rel = relay.Relay(dead, "qwen-a", find=lambda d: ("qwen-b", url, 49152) if d == dead else None)
        assert await through(rel) == b"from b"
        assert (rel.name, rel.url) == ("qwen-b", url)
        assert await through(rel) == b"from b"     # and stays there
        srv.close()
    asyncio.run(run())
    assert "moved to qwen-b" in log_in_tmp.read_text()


def test_stays_when_no_other_server_answers():
    async def run():
        dead = f"http://127.0.0.1:{free_port()}"
        rel = relay.Relay(dead, "qwen-a", find=lambda d: None)
        assert await through(rel) == b""           # this request fails; the client retries
        assert rel.url == dead
    asyncio.run(run())


def test_tailnet_servers_lists_online_qwen_machines(monkeypatch):
    monkeypatch.delenv("QWEN_SERVER", raising=False)
    status = {"Peer": {
        "a": {"DNSName": "qwen-colab-t4.tail1.ts.net.", "Online": True, "TailscaleIPs": ["100.1.1.1", "fd7a::1"]},
        "b": {"DNSName": "qwen-colab-t4-1.tail1.ts.net.", "Online": False, "TailscaleIPs": ["100.1.1.2"]},
        "c": {"DNSName": "macbook.tail1.ts.net.", "Online": True, "TailscaleIPs": ["100.1.1.3"]},
        "d": {"DNSName": "qwen-kaggle-tpu.tail1.ts.net.", "Online": True, "TailscaleIPs": ["100.1.1.4"]}}}
    assert relay.tailnet_servers(status) == [("qwen-colab-t4", "http://100.1.1.1:8091"),
                                             ("qwen-kaggle-tpu", "http://100.1.1.4:8091")]
    monkeypatch.setenv("QWEN_SERVER", "tpu")
    assert relay.tailnet_servers(status) == [("qwen-kaggle-tpu", "http://100.1.1.4:8091")]


@pytest.mark.skipif(os.name == "nt", reason="Windows doesn't allow setting the segment size")
def test_connections_to_the_server_use_small_segments():
    async def run():
        srv, url = await fake_server(b"")
        _, w = await relay.Relay(url, "qwen-a")._open(url)
        mss = w.get_extra_info("socket").getsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG)
        w.close()
        srv.close()
        return mss
    assert asyncio.run(run()) == relay.MSS

"""Pure functions of qwen_colab_server.py: GPU layer split, speed line, crash-log excerpt, tailnet names,
log timestamps and rotation.

Run: pip install pytest && pytest
"""
import importlib.util
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "qwen_colab_server.py"
spec = importlib.util.spec_from_file_location("qwen_colab_server", SCRIPT)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

T4 = dict(name="Tesla T4", vram=15360 * 2**20, cc="75")


def test_single_gpu_has_no_split():
    assert server.tensor_split([T4], mtp=True, ub=1024) is None


def test_last_gpu_gets_fewer_layers():
    first, last = map(float, server.tensor_split([T4, T4], mtp=True, ub=1024).split(","))
    assert last < first


def test_mtp_and_bigger_batches_shrink_the_last_gpu_share():
    def last_share(mtp, ub):
        return float(server.tensor_split([T4, T4], mtp=mtp, ub=ub).split(",")[-1])
    assert last_share(False, 1024) > last_share(True, 1024) > last_share(True, 2048)


def test_speed_line_from_llama_server_timings():
    data = {"timings": {"prompt_per_second": 241.7, "predicted_per_second": 12.94,
                        "draft_n": 96, "draft_n_accepted": 71}}
    assert server.speed_text(data, 17.3) == (
        "prompt 242 tok/s, generation 12.9 tok/s (MTP accepted 71 of 96 drafted tokens)")


def test_speed_line_from_usage_only():
    data = {"usage": {"prompt_tokens": 1412, "completion_tokens": 128}}
    assert server.speed_text(data, 3.14).startswith("1412 prompt + 128 generated tokens in 3.1 s")


def test_no_speed_line_without_numbers():
    assert server.speed_text({}, 1.0) is None


@pytest.fixture
def crash_log(tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text(
        "srv  update_slots: prompt processing progress, n_tokens = 2048\n"
        "E CUDA error: out of memory\n"
        "E   current device: 1, in function cublas_handle at common.cuh:1509\n"
        "/bin/libggml-base.so.1(ggml_abort+0x15b)[0x7c1ca89fd36b]\n"
        "/bin/libggml-cuda.so(+0x32fd55)[0x7c1c9284ed55]\n"
        "/usr/lib/x86_64-linux-gnu/libc.so.6(__libc_start_main+0x8b)[0x7c1ca984e28b]\n")
    return log


def test_log_excerpt_shows_the_error_not_only_the_backtrace(crash_log):
    excerpt = server.log_excerpt(crash_log)
    assert "CUDA error: out of memory" in excerpt
    assert "current device: 1" in excerpt


def test_log_excerpt_without_errors_is_the_tail(tmp_path):
    log = tmp_path / "ok.log"
    log.write_text("".join(f"line {i}\n" for i in range(40)))
    assert server.log_excerpt(log, n=3) == "line 37\nline 38\nline 39\n"


@pytest.mark.parametrize("names, label", [(["Tesla T4"], "t4"), (["Tesla T4", "Tesla T4"], "2xt4"),
                                          (["NVIDIA A100-SXM4-40GB"], "a100"), (["NVIDIA L4"], "l4"),
                                          (["Tesla P100-PCIE-16GB"], "p100")])
def test_gpu_label(names, label):
    assert server.gpu_label([dict(T4, name=n) for n in names]) == label


def test_node_name_is_a_valid_tailnet_hostname():
    name = server.node_name("2xt4")
    assert name == f"qwen-{server.PLATFORM}-2xt4"
    assert all(c.isalnum() or c == "-" for c in name) and name == name.lower()


def test_log_excerpt_skips_the_backtrace_in_a_stamped_log(tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text("".join(f"2026-12-04T13:11:26.{i:03d}Z {line}\n" for i, line in enumerate([
        "I slot launch_slot_: id  0 | task 7 | processing task",
        "E CUDA error: out of memory",
        "/bin/libggml-base.so.1(ggml_abort+0x15b)[0x7c1ca89fd36b]",
        "/usr/lib/x86_64-linux-gnu/libc.so.6(__libc_start_main+0x8b)[0x7c1ca984e28b]"])))
    excerpt = server.log_excerpt(log)
    assert "CUDA error: out of memory" in excerpt
    assert excerpt.rstrip().endswith("[0x7c1ca984e28b]")       # the error is the hit, not a frame line


def test_now_is_utc_with_milliseconds():
    assert server.STAMP.match(server.now() + " ")


def test_popen_stamped_prefixes_each_line(tmp_path):
    log = tmp_path / "out.log"
    proc = server.popen_stamped([sys.executable, "-c", "print('one'); print('two')"], log)
    proc.wait()
    for _ in range(50):                            # the copying thread finishes just after the child
        lines = log.read_text().splitlines()
        if len(lines) == 2:
            break
        time.sleep(0.05)
    assert [server.STAMP.sub("", line) for line in lines] == ["one", "two"]
    assert all(server.STAMP.match(line) for line in lines)


def test_rotate_leaves_small_logs_alone(tmp_path):
    log = tmp_path / "a.log"
    log.write_text("x" * 10)
    assert not server.rotate(log, max_bytes=100)
    assert not (tmp_path / "a.log.1").exists()


def test_rotate_keeps_the_writer_going_and_drops_the_oldest(tmp_path):
    log = tmp_path / "a.log"
    writer = open(log, "ab")                       # like a running server's log handle
    for n in range(4):
        writer.write(f"round {n}\n".encode() * 20); writer.flush()
        assert server.rotate(log, max_bytes=100, keep=2)
    writer.write(b"after\n"); writer.flush()
    assert log.read_bytes() == b"after\n"         # truncated in place, writer appends at the new end
    assert (tmp_path / "a.log.1").read_text().startswith("round 3")
    assert (tmp_path / "a.log.2").read_text().startswith("round 2")
    assert not (tmp_path / "a.log.3").exists()


def test_fetch_creates_the_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)          # sh() logs the command
    src = tmp_path / "src.txt"
    src.write_text("data")
    dest = tmp_path / "bin" / "tool.tgz"                     # bin/ doesn't exist yet
    server.fetch(src.as_uri(), dest)
    assert dest.read_text() == "data"


def test_a_failed_tailscale_install_leaves_the_server_running(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "secret", lambda name: "tskey-test")
    def broken():
        raise server.subprocess.CalledProcessError(23, ["curl"])
    monkeypatch.setattr(server, "install_tailscale", broken)
    assert server.start_tailnet("qwen-test") == (None, None)
    assert "could not install Tailscale" in (tmp_path / "supervisor.log").read_text()


def test_kaggle_never_starts_tailscale(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "PLATFORM", "kaggle")
    monkeypatch.setattr(server, "secret", lambda name: "tskey-test")
    monkeypatch.setattr(server, "install_tailscale", lambda: pytest.fail("must not install Tailscale"))
    assert server.start_tailnet("qwen-kaggle-2xt4") == (None, None)


def test_banner_for_a_server_on_the_tailnet_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "secret", lambda name: "x")
    server.banner(None, dict(ctx=49152, mtp=True), dict(quant="IQ3_XS", name="qwen-colab-t4"),
                  "http://100.1.2.3:8091")
    out = capsys.readouterr().out
    assert "tailnet only" in out and "curl http://100.1.2.3:8091/v1/models" in out and "None" not in out


def test_a_server_on_the_tailnet_leaves_ngrok_alone(tmp_path, monkeypatch):
    class Proc:
        returncode = None
        def poll(self):
            return None
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "secret", lambda name: "x")
    monkeypatch.setattr(server, "up", lambda srv, timeout: True)
    monkeypatch.setattr(server, "start_tailnet", lambda name: (Proc(), "http://100.1.2.3:8091"))
    monkeypatch.setattr(server, "start_tunnel", lambda *a: pytest.fail("must not open ngrok"))
    monkeypatch.setattr(server, "public_ok", lambda url: pytest.fail("no public URL to check"))
    monkeypatch.setattr(server, "status_line", lambda *a: "status")
    ticks = iter(range(3))
    def sleep(_):
        if next(ticks) == 2:
            raise KeyboardInterrupt                        # stop supervising after a few rounds
    monkeypatch.setattr(server.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        server.serve(lambda a: Proc(), [dict(ctx=49152, mtp=True)],
                     dict(quant="IQ3_XS", name="qwen-colab-t4"), tmp_path / "llama-server.log")
    assert "ngrok URL is left for a Kaggle server" in (tmp_path / "supervisor.log").read_text()

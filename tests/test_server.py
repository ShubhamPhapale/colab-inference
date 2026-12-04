"""Pure functions of qwen_colab_server.py: GPU layer split, speed line, crash-log excerpt, tailnet names.

Run: pip install pytest && pytest
"""
import importlib.util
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

"""The repo's chat template (templates/qwen3.8-27b.jinja) against Qwen's own behaviour.

Run: pip install pytest jinja2 && pytest
"""
from pathlib import Path

import jinja2
import pytest

TEMPLATE = (Path(__file__).resolve().parent.parent / "templates" / "qwen3.8-27b.jinja").read_text()


def raise_exception(message):
    raise ValueError(message)


ENV = jinja2.Environment()
ENV.globals["raise_exception"] = raise_exception
COMPILED = ENV.from_string(TEMPLATE)
CHAT = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "hi"}]


def render(messages=CHAT, **kwargs):
    return COMPILED.render(messages=messages, add_generation_prompt=True, **kwargs)


@pytest.mark.parametrize("effort", ["low", "medium", "xhigh"])
def test_native_effort_levels_render(effort):
    assert render(reasoning_effort=effort).endswith("<|im_start|>assistant\n<think>\n")


def test_effort_levels_differ():
    assert len({render(reasoning_effort=e) for e in ("low", "medium", "xhigh")}) == 3


@pytest.mark.parametrize("alias, native", [("high", "xhigh"), ("max", "xhigh"),
                                           ("minimal", "low"), ("none", "low")])
def test_other_clients_effort_names_map_to_native_levels(alias, native):
    assert render(reasoning_effort=alias) == render(reasoning_effort=native)


def test_default_effort_is_medium():
    assert render() == render(reasoning_effort="medium")


def test_unknown_effort_is_still_an_error():
    with pytest.raises(ValueError, match="Unexpected reasoning effort"):
        render(reasoning_effort="extreme")


def test_thinking_off_closes_the_think_block():
    assert render(enable_thinking=False).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_later_system_messages_are_rendered_not_rejected():
    messages = CHAT + [{"role": "assistant", "content": "hello"},
                       {"role": "system", "content": "Later instruction."},
                       {"role": "user", "content": "next"}]
    assert "<|im_start|>system\nLater instruction.<|im_end|>\n" in render(messages)


def test_tool_call_round_trip_renders():
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    messages = CHAT + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}}]},
        {"role": "tool", "content": "print(1)"},
        {"role": "user", "content": "thanks"}]
    out = render(messages, tools=tools)
    assert "read_file" in out and "print(1)" in out

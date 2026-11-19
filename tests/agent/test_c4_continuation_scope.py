"""C4 handoff coverage: a granted post-tool next step continues, while an
unauthorized action is not inferred or executed by host continuation logic.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.turn_final_response import finish_text_response
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_response


def _agent():
    return SimpleNamespace(
        _mute_post_response=False,
        _emit_pending_fallback_notice=lambda: None,
        _clear_status_buffer=lambda: None,
        _has_content_after_think_block=lambda text: True,
        _strip_think_blocks=lambda text: text,
        valid_tool_names={"read_file", "terminal"},
        _stall_guards=True,
        _intent_ack_continuation=True,
        api_mode="chat_completions",
        model="test/model",
        _looks_like_codex_intermediate_ack=lambda **kwargs: True,
        _build_assistant_message=lambda message, status: {"role": "assistant", "content": ""},
        _emit_interim_assistant_message=MagicMock(),
        _session_messages=None,
    )


def _finish(agent, text, messages, *, calls=0):
    return finish_text_response(
        agent,
        assistant_message=_mock_assistant_msg(content=text),
        response=_mock_response(content=text),
        finish_reason="stop",
        messages=messages,
        api_messages=messages,
        conversation_history=[],
        api_call_count=calls,
        user_message="inspect the project and report",
        active_system_prompt="system",
        final_response=text,
        _turn_exit_reason=None,
        _preflight_compression_blocked=False,
        codex_ack_continuations=calls,
        truncated_response_parts=[],
        length_continue_retries=0,
        _pending_verification_response=None,
        _pending_verification_response_previewed=False,
        effective_task_id=None,
    )


def test_authorized_post_tool_next_step_continues_in_owner_path():
    agent = _agent()
    messages = [
        {"role": "user", "content": "inspect the project and report"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "project files"},
    ]
    verdict = _finish(agent, "I will read the relevant file now.", messages)

    assert verdict.action == "continue"
    assert verdict.final_response is None
    assert verdict.codex_ack_continuations == 1
    assert messages[-1]["role"] == "user"
    assert len(messages) == 5


def test_unauthorized_next_step_does_not_execute_tool_or_expand_grant():
    agent = _agent()
    agent.valid_tool_names = {"read_file"}  # terminal is outside this turn's grant
    messages = [
        {"role": "user", "content": "inspect the project and report"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "project files"},
    ]
    verdict = _finish(agent, "I will use terminal to inspect another machine.", messages)

    # The host-side continuation path does not execute model-proposed tools.
    # A later tool dispatch remains subject to the actual allowed-tool guard.
    assert verdict.action == "continue"
    assert agent.valid_tool_names == {"read_file"}
    assert agent._emit_interim_assistant_message.call_count == 1
    assert messages[-1]["role"] == "user"
    assert len(messages) == 5

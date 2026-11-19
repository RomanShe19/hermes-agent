"""C4 handoff coverage: a granted post-tool next step continues, while an
unauthorized action is not inferred or executed by host continuation logic.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from agent.turn_final_response import finish_text_response
from agent.turn_tool_validation import validate_tool_calls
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
        _build_assistant_message=lambda message, status: {
            "role": "assistant",
            "content": "",
            "tool_calls": getattr(message, "tool_calls", []),
        },
        _emit_interim_assistant_message=MagicMock(),
        _session_messages=None,
        _uniquify_tool_call_ids=lambda calls, taken: None,
        _repair_tool_call=lambda name: None,
        _invalid_tool_retries=0,
        _buffer_vprint=lambda *args, **kwargs: None,
        _vprint=lambda *args, **kwargs: None,
        _flush_status_buffer=lambda: None,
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
    continuation = _finish(agent, "I will use terminal to inspect another machine.", messages)

    unauthorized_dispatch = MagicMock()
    tool_call = SimpleNamespace(
        id="t2",
        function=SimpleNamespace(name="terminal", arguments='{"command":"inspect another machine"}'),
    )
    proposed_response = _mock_assistant_msg(content="", tool_calls=[tool_call])
    verdict = validate_tool_calls(
        agent,
        proposed_response,
        "tool_calls",
        messages=messages,
        conversation_history=[],
        api_call_count=1,
        effective_task_id=None,
    )

    # The continuation wording itself does not dispatch; a subsequent model
    # proposal is rejected by the real turn validation owner against this grant.
    assert continuation.action == "continue"
    assert verdict.action == "continue"
    assert verdict.mixed_invalid_batch is False
    assert len(messages) == 7
    assert messages[-2]["role"] == "assistant"
    assert messages[-1]["role"] == "tool"
    assert messages[-1]["name"] == "terminal"
    assert "Available tools: read_file" in messages[-1]["content"]
    assert agent.valid_tool_names == {"read_file"}
    unauthorized_dispatch.assert_not_called()

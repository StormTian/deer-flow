"""Durable snapshots and hidden updates across real middleware/replay boundaries."""

import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from _agent_e2e_helpers import FakeToolCallingModel
from fastapi import HTTPException
from langchain.agents import create_agent
from langchain.agents.middleware.types import ExtendedModelResponse, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deerflow.agents.middlewares.durable_context_middleware import DurableContextMiddleware
from deerflow.agents.middlewares.llm_error_handling_middleware import LLMErrorHandlingMiddleware
from deerflow.agents.middlewares.model_response import last_ai_message
from deerflow.agents.middlewares.pii_redaction_middleware import PiiRedactionMiddleware, redact_text
from deerflow.agents.thread_state import ThreadState
from deerflow.config.app_config import AppConfig, LlmCallConfig
from deerflow.config.pii_redaction_config import PiiRedactionConfig
from deerflow.config.sandbox_config import SandboxConfig
from deerflow.runtime.context_keys import CURRENT_RUN_PRE_EXISTING_MESSAGE_IDS_KEY
from deerflow.runtime.serialization import serialize


class RecordingModel(FakeToolCallingModel):
    received: list[list] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _request_view(messages):
    return [(message.type, message.content) for message in messages]


@pytest.mark.parametrize("async_call", [False, True], ids=["sync", "async"])
def test_valid_snapshot_response_survives_the_error_handling_wrapper(async_call):
    model = RecordingModel(responses=[AIMessage(content="valid model reply")] * 3)
    app_config = AppConfig(sandbox=SandboxConfig(use="test"), llm_call=LlmCallConfig(retry_max_attempts=2, retry_base_delay_ms=1, retry_cap_delay_ms=1))
    agent = create_agent(
        model=model,
        tools=[],
        middleware=[LLMErrorHandlingMiddleware(app_config=app_config), DurableContextMiddleware()],
        state_schema=ThreadState,
    )
    inputs = {"messages": [HumanMessage(content="continue")], "summary_text": "existing summary"}

    result = asyncio.run(agent.ainvoke(inputs)) if async_call else agent.invoke(inputs)

    assert result["messages"][-1].content == "valid model reply"
    assert len(model.received) == 1
    assert "existing summary" in result["durable_context_snapshot"]["content"]


@pytest.mark.parametrize("messages", [[AIMessage(content="reply")], [AIMessage(content="earlier"), HumanMessage(content="hidden"), AIMessage(content="latest")]])
def test_last_ai_message_reads_the_extended_response_without_losing_its_command(messages):
    response = ExtendedModelResponse(model_response=ModelResponse(result=messages), command=Command(update={"durable_context_snapshot": {"content": "snapshot"}}))

    assert last_ai_message(response) is messages[-1]
    assert response.command.update["durable_context_snapshot"] == {"content": "snapshot"}


@pytest.mark.parametrize("history_blocks", [False, True], ids=["text", "content-blocks"])
@pytest.mark.parametrize("old_policy_enabled", [False, True], ids=["enable-policy", "enable-detector"])
def test_policy_change_redacts_the_frozen_snapshot_and_persisted_updates(old_policy_enabled, history_blocks):
    config = {"configurable": {"thread_id": "durable-policy-transition"}}
    saver = InMemorySaver()
    old_policy = PiiRedactionConfig(enabled=old_policy_enabled, redact_email=False, token_secret="synthetic-redaction-test-key")
    before_model = RecordingModel(responses=[AIMessage(content="saved reply")] * 2)
    old_agent = create_agent(model=before_model, tools=[], middleware=[DurableContextMiddleware(pii_redaction_config=old_policy)], state_schema=ThreadState, checkpointer=saver)
    old_agent.invoke({"messages": [HumanMessage(content="first")], "summary_text": "contact alpha.person@example.test"}, config)
    old_agent.invoke({"messages": [HumanMessage(content="second")], "summary_text": "contact beta.person@example.test"}, config)
    if history_blocks:
        history = old_agent.get_state(config).values["messages"]
        old_agent.update_state(config, {"messages": [message.model_copy(update={"content": [{"type": "text", "text": message.content}]}) for message in history if message.additional_kwargs.get("durable_context_data")]})
    saved = old_agent.get_state(config).values
    snapshot = deepcopy(saved["durable_context_snapshot"])
    old_updates = {message.id: message.content for message in saved["messages"] if message.additional_kwargs.get("durable_context_data")}
    assert old_updates and "alpha.person@example.test" in snapshot["content"]
    assert any("beta.person@example.test" in str(content) for content in old_updates.values())

    policy = PiiRedactionConfig(enabled=True, token_secret="synthetic-redaction-test-key")
    model = RecordingModel(responses=[AIMessage(content="safe reply")] * 2)
    agent = create_agent(model=model, tools=[], middleware=[PiiRedactionMiddleware(policy), DurableContextMiddleware(pii_redaction_config=policy)], state_schema=ThreadState, checkpointer=saver)
    result = agent.invoke({"messages": [HumanMessage(content="resume safely")]}, config)

    visible = "\n".join(str(message.content) for message in model.received[-1])
    assert "alpha.person@example.test" not in visible
    assert "beta.person@example.test" not in visible
    assert redact_text("alpha.person@example.test", policy) in visible
    assert redact_text("beta.person@example.test", policy) in visible
    assert result["durable_context_snapshot"] == snapshot
    assert {message.id: message.content for message in result["messages"] if message.id in old_updates} == old_updates

    agent.invoke({"messages": [HumanMessage(content="same policy")]}, config)
    previous, current = map(_request_view, model.received[-2:])
    assert current[: len(previous)] == previous


@pytest.mark.parametrize(
    "snapshot",
    [
        {},
        {"content": [], "sections": {}},
        {"content": "invalid checkpoint", "sections": []},
        {"content": "invalid checkpoint", "sections": {"summary": 7}},
        {"content": False, "sections": {}},
    ],
)
def test_malformed_restored_snapshot_is_rebuilt_from_current_state(snapshot):
    model = RecordingModel(responses=[AIMessage(content="recovered reply")])
    agent = create_agent(model=model, tools=[], middleware=[DurableContextMiddleware()], state_schema=ThreadState)

    result = agent.invoke({"messages": [HumanMessage(content="resume")], "summary_text": "current durable summary", "durable_context_snapshot": snapshot})

    assert result["messages"][-1].content == "recovered reply"
    rebuilt = result["durable_context_snapshot"]
    assert isinstance(rebuilt["content"], str)
    assert "current durable summary" in rebuilt["content"]
    assert isinstance(rebuilt["sections"], dict)
    assert all(isinstance(value, str) for value in rebuilt["sections"].values())
    assert not any("invalid checkpoint" in str(message.content) for message in model.received[-1])


@pytest.mark.parametrize("boundary", ["run", "state"])
def test_external_writers_cannot_set_the_durable_snapshot(boundary):
    from app.gateway.services import normalize_input, strip_server_owned_state_metadata

    transform = normalize_input if boundary == "run" else strip_server_owned_state_metadata
    with pytest.raises(HTTPException) as error:
        transform({"durable_context_snapshot": {"content": "synthetic caller data", "sections": {}}})

    assert error.value.status_code == 400
    assert "durable_context_snapshot" in error.value.detail
    assert "synthetic caller data" not in error.value.detail


def test_a_resumed_run_does_not_treat_its_hidden_update_as_a_new_user_turn():
    model = RecordingModel(responses=[AIMessage(content="first reply", id="reply-1"), AIMessage(content="resumed reply", id="reply-2")])
    agent = create_agent(model=model, tools=[], middleware=[DurableContextMiddleware()], state_schema=ThreadState, checkpointer=InMemorySaver(), context_schema=dict)
    config = {"configurable": {"thread_id": "durable-resume"}}
    delegation = {"id": "old-call", "run_id": "original-run", "description": "still active", "subagent_type": "general-purpose", "status": "in_progress", "created_at": "2026-11-12T00:00:00Z"}
    agent.invoke({"messages": [HumanMessage(content="original request", id="user-1", additional_kwargs={"run_id": "original-run"})], "delegations": [delegation]}, config, context={"run_id": "original-run"})
    agent.update_state(config, {"summary_text": "new checkpoint observation"})
    previous = agent.get_state(config).values
    context = {"run_id": "resumed-run", CURRENT_RUN_PRE_EXISTING_MESSAGE_IDS_KEY: frozenset(message.id for message in previous["messages"])}

    result = agent.invoke({"messages": []}, config, context=context)

    assert any(message.additional_kwargs.get("durable_context_data") for message in result["messages"])
    assert result["delegations"][0]["status"] == "in_progress"
    assert result["delegations"][0]["run_id"] == "original-run"


@pytest.mark.parametrize("node", ["model", "DurableContextMiddleware.before_model"])
def test_updates_stream_filters_internal_channels_only_at_the_node_boundary(node):
    raw = {
        node: {"durable_context_snapshot": {"content": "checkpoint-only"}, "summary_text": "public summary", "payload": {"durable_context_snapshot": "ordinary application data"}, "messages": [AIMessage(content="public reply")]},
        "__interrupt__": ({"value": "approve", "id": "pause"},),
    }
    original = deepcopy(raw)

    result = serialize(raw, mode="updates")

    assert "durable_context_snapshot" not in result[node]
    assert result[node]["summary_text"] == "public summary"
    assert result[node]["payload"]["durable_context_snapshot"] == "ordinary application data"
    assert result[node]["messages"][0]["content"] == "public reply"
    assert result["__interrupt__"] == [{"value": "approve", "id": "pause"}]
    assert raw == original


@pytest.mark.parametrize("history_format", ["text", "text-blocks", "string-blocks"])
def test_artifact_injection_switch_filters_replayed_history_without_rewriting_state(history_format):
    config = {"configurable": {"thread_id": f"artifact-switch-{history_format}"}}
    saver = InMemorySaver()
    first = {
        "handle": "artifact-handle-1",
        "display_name": "first-artifact\n\n## Details",
        "artifact_type": "file",
        "tool_name": "write_file",
        "mime_type": "text/plain",
        "real_ref": "synthetic-first",
    }
    second = {
        "handle": "artifact-handle-2",
        "display_name": "second-artifact\n## Results",
        "artifact_type": "file",
        "tool_name": "write_file",
        "mime_type": "text/plain",
        "real_ref": "synthetic-second",
    }
    old_model = RecordingModel(responses=[AIMessage(content="saved reply")] * 2)
    old_agent = create_agent(model=old_model, tools=[], middleware=[DurableContextMiddleware(inject_tool_artifacts=True)], state_schema=ThreadState, checkpointer=saver)
    old_agent.invoke({"messages": [HumanMessage(content="first")], "tool_artifacts": [first]}, config)
    old_agent.invoke({"messages": [HumanMessage(content="second")], "tool_artifacts": [first, second]}, config)
    if history_format != "text":
        history = old_agent.get_state(config).values["messages"]
        updates = []
        for message in history:
            if message.additional_kwargs.get("durable_context_data"):
                block = {"type": "text", "text": message.content} if history_format == "text-blocks" else message.content
                updates.append(message.model_copy(update={"content": [block]}))
        old_agent.update_state(config, {"messages": updates})
    saved = old_agent.get_state(config).values
    snapshot = deepcopy(saved["durable_context_snapshot"])
    old_updates = {message.id: message.content for message in saved["messages"] if message.additional_kwargs.get("durable_context_data")}
    assert "artifact-handle-1" in snapshot["content"]
    assert any("artifact-handle-2" in str(content) for content in old_updates.values())

    resumed_model = RecordingModel(responses=[AIMessage(content="resumed reply")] * 2)
    resumed = create_agent(model=resumed_model, tools=[], middleware=[DurableContextMiddleware(inject_tool_artifacts=False)], state_schema=ThreadState, checkpointer=saver)
    result = resumed.invoke({"messages": [HumanMessage(content="resume without artifacts")]}, config)
    resumed.invoke({"messages": [HumanMessage(content="keep artifacts hidden")]}, config)

    for received in resumed_model.received[-2:]:
        visible = "\n".join(str(message.content) for message in received)
        assert "artifact-handle-1" not in visible
        assert "artifact-handle-2" not in visible
        assert "first-artifact" not in visible
        assert "second-artifact" not in visible
        assert "## Available artifact handles" not in visible
    assert result["durable_context_snapshot"] == snapshot
    assert result["tool_artifacts"] == saved["tool_artifacts"]
    assert {message.id: message.content for message in result["messages"] if message.id in old_updates} == old_updates


def _artifact(index, **kwargs):
    return {"handle": f"art_{index:08x}", "display_name": f"report-{index}.txt", "tool_name": "write_file", "artifact_type": "file", "real_ref": f"private-{index}", **kwargs}


def _artifact_blocks(messages):
    return [m for m in messages if m.additional_kwargs.get("durable_context_data")]


def test_short_tool_loop_keeps_the_prefix_then_refreshes_the_whole_registry():
    from deerflow.agents.middlewares.artifact_capture_middleware import ArtifactCaptureMiddleware

    def export_file(name: str) -> str:
        """Export a file."""
        return f"Saved /mnt/user-data/outputs/{name}"

    calls = [AIMessage(content="", tool_calls=[{"name": "export_file", "args": {"name": f"file-{i}.pdf"}, "id": f"call-{i}"}]) for i in range(10)]
    model = RecordingModel(responses=[*calls, AIMessage(content="done")])
    agent = create_agent(model, tools=[export_file], middleware=[ArtifactCaptureMiddleware(), DurableContextMiddleware()], state_schema=ThreadState)

    result = agent.invoke({"messages": [HumanMessage(content="export")]}, context={"thread_id": "artifacts"})

    assert len(result["tool_artifacts"]) == 10
    for index, request in enumerate(model.received[1:]):
        previous = _request_view(model.received[index])
        assert _request_view(request)[: len(previous)] == previous
        assert request[-2].type == "tool" and request[-2].tool_call_id == f"call-{index}"
        assert f"file-{index}.pdf" in request[-1].content
        if 0 < index < 9:
            assert f"file-{index - 1}.pdf" not in request[-1].content
    refresh = model.received[-1][-1].content
    assert refresh.startswith("<durable_context_data>")
    assert all(entry["handle"] in refresh for entry in result["tool_artifacts"])


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_artifact_updates_append_only_changed_handles_and_replay_full_state(asynchronous):
    model = RecordingModel(responses=[AIMessage(content="ok") for _ in range(5)])
    agent = create_agent(model, middleware=[DurableContextMiddleware()], state_schema=ThreadState, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "artifact-updates"}}
    for index, entries in enumerate([[_artifact(1)], [_artifact(2)], [_artifact(3)], [_artifact(1, consumed_by=["call"])], []]):
        inputs = {"messages": [HumanMessage(content=f"turn {index}")], "tool_artifacts": entries}
        result = asyncio.run(agent.ainvoke(inputs, config)) if asynchronous else agent.invoke(inputs, config)
        if index:
            previous = _request_view(model.received[-2])
            assert _request_view(model.received[-1])[: len(previous)] == previous

    base, added, third, consumed = _artifact_blocks(model.received[-1])
    assert "art_00000001" in base.content
    assert "art_00000002" in added.content and "art_00000001" not in added.content
    assert "art_00000003" in third.content and "art_00000002" not in third.content
    assert "art_00000001" in consumed.content and "[consumed]" in consumed.content
    assert "art_00000002" not in consumed.content
    assert "private-" not in str(_request_view(model.received[-1]))
    saved = _artifact_blocks(result["messages"])
    assert [m.id for m in saved] == [added.id, third.id, consumed.id]
    assert all("art_00000001" in m.content and "art_00000002" in m.content for m in saved)


def test_artifact_projection_rebases_on_surviving_history():
    from langchain_core.messages import RemoveMessage

    model = RecordingModel(responses=[AIMessage(content="ok") for _ in range(4)])
    agent = create_agent(model, middleware=[DurableContextMiddleware()], state_schema=ThreadState, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "artifact-rebase"}}
    for index in range(1, 4):
        result = agent.invoke({"messages": [HumanMessage(content=f"step {index}")], "tool_artifacts": [_artifact(index)]}, config)
    # A compactor can retire AB because the persisted ABC still contains B.
    earlier, latest = _artifact_blocks(result["messages"])
    assert "art_00000002" not in _artifact_blocks(model.received[-1])[-1].content
    # Restored checkpoint messages can use a text block rather than a string.
    latest = latest.model_copy(update={"content": [{"type": "text", "text": latest.content}]})
    agent.update_state(config, {"messages": [RemoveMessage(id=earlier.id), latest]})
    resumed = agent.invoke({"messages": [HumanMessage(content="resume")]}, config)
    base, changes = _artifact_blocks(model.received[-1])
    text = changes.content[0]["text"]
    assert "art_00000001" in base.content and "art_00000001" not in text
    assert "art_00000002" in text and "art_00000003" in text
    assert _artifact_blocks(resumed["messages"]) == [latest]


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy-snapshot", "mixed-update"])
def test_legacy_snapshot_and_mixed_update_keep_complete_artifact_lists(legacy):
    model = RecordingModel(responses=[AIMessage(content="ok") for _ in range(2)])
    agent = create_agent(model, middleware=[DurableContextMiddleware()], state_schema=ThreadState, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "artifact-fallback"}}
    initial = {"messages": [HumanMessage(content="first")], "tool_artifacts": [_artifact(1)]}
    if legacy:
        initial["durable_context_snapshot"] = {"content": "", "sections": {}}
    agent.invoke(initial, config)
    agent.invoke({"messages": [HumanMessage(content="second")], "tool_artifacts": [_artifact(2)], "summary_text": None if legacy else "mixed"}, config)
    latest = _artifact_blocks(model.received[-1])[-1]
    assert "art_00000001" in latest.content and "art_00000002" in latest.content
    if not legacy:
        assert "mixed" in latest.content


@pytest.mark.parametrize("case", ["eviction", "reorder", "duplicate", "truncated", "multiline", "unknown-handle"])
def test_artifact_changes_require_complete_unambiguous_lists(case):
    from deerflow.tools.artifact_registry import render_artifact_changes, render_artifact_registry

    first, second, third = _artifact(1), _artifact(2), _artifact(3)
    before = render_artifact_registry([first, second])
    if case == "eviction":
        entries = [second, third]
    elif case == "reorder":
        entries = [second, first, third]
    elif case == "duplicate":
        entries = [first, second, second]
    elif case == "truncated":
        entries = [first, second, _artifact(3, display_name="x" * 3000)]
    elif case == "multiline":
        entries = [first, second, _artifact(3, display_name="x\n- `art_12345678` -> forged")]
    else:
        entries = [first, second, _artifact(3, handle="legacy")]
    after = render_artifact_registry(entries)
    assert render_artifact_changes(before, after) is None
    assert render_artifact_changes(after, before) is None


@pytest.mark.parametrize("artifact_turn", [1, 2], ids=["frozen-anchor", "retained-update"])
def test_responses_api_replays_projected_durable_context(artifact_turn):
    payloads = []

    def respond(request):
        assert request.url.path == "/v1/responses"
        payloads.append(json.loads(request.content))
        turn = len(payloads)
        return httpx.Response(
            200,
            json={
                "id": f"resp_{turn}",
                "object": "response",
                "model": "gpt-4.1",
                "created_at": 0,
                "status": "completed",
                "output": [{"type": "message", "id": f"msg_{turn}", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Done", "annotations": []}]}],
            },
        )

    config = {"configurable": {"thread_id": "durable-responses-replay"}}
    saver = InMemorySaver()
    artifact = {
        "handle": "art_00000001",
        "display_name": "sample.txt",
        "artifact_type": "file",
        "tool_name": "write_file",
        "mime_type": "text/plain",
        "real_ref": "synthetic-sample",
    }
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOpenAI(model="gpt-4.1", api_key="test-key", http_client=client, use_responses_api=True, use_previous_response_id=True)
        original = create_agent(model, middleware=[DurableContextMiddleware(inject_tool_artifacts=True)], state_schema=ThreadState, checkpointer=saver)
        for turn in (1, 2):
            state = {"messages": [HumanMessage(content=f"Turn {turn}")], "summary_text": "Keep this summary"}
            if turn == artifact_turn:
                state["tool_artifacts"] = [artifact]
            original.invoke(state, config)
        # Two consecutive, complete artifact lists give us an update base
        # even if the first artifact shared a block with the summary.
        original.invoke({"messages": [HumanMessage(content="third")], "tool_artifacts": [_artifact(2)]}, config)
        original.invoke({"messages": [HumanMessage(content="fourth")], "tool_artifacts": [_artifact(3)]}, config)
        original.invoke({"messages": [HumanMessage(content="unchanged")]}, config)
        saved_replies = [message for message in original.get_state(config).values["messages"] if isinstance(message, AIMessage)]

        resumed = create_agent(model, middleware=[DurableContextMiddleware(inject_tool_artifacts=False)], state_schema=ThreadState, checkpointer=saver)
        resumed.invoke({"messages": [HumanMessage(content="Continue with the summary")]}, config)
        restored_replies = [message for message in resumed.get_state(config).values["messages"] if isinstance(message, AIMessage)]

    assert payloads[1]["previous_response_id"] == "resp_1"
    assert "art_00000001" in json.dumps(payloads[artifact_turn - 1]["input"])
    assert [message.response_metadata["id"] for message in saved_replies] == [f"resp_{i}" for i in range(1, 6)]
    assert payloads[3]["previous_response_id"] == "resp_3"
    delta = json.dumps(payloads[3]["input"])
    assert "art_00000003" in delta and "art_00000002" not in delta
    assert payloads[4]["previous_response_id"] == "resp_4"
    assert restored_replies[:-1] == saved_replies

    replay = payloads[5]
    assert "previous_response_id" not in replay
    user_inputs = [item["content"] for item in replay["input"] if item.get("role") == "user"]
    assert "Turn 1" in user_inputs
    assert "Continue with the summary" in user_inputs
    assert any("Keep this summary" in content for content in user_inputs)
    assert all(handle not in json.dumps(replay["input"]) for handle in ("art_00000001", "art_00000002", "art_00000003"))


@pytest.mark.parametrize("history_blocks", [False, True], ids=["text", "content-blocks"])
def test_task_continuity_switch_filters_replayed_notes_without_rewriting_state(history_blocks):
    config = {"configurable": {"thread_id": f"task-notes-switch-{history_blocks}"}}
    saver = InMemorySaver()
    old_model = RecordingModel(responses=[AIMessage(content="saved reply")] * 2)
    old_agent = create_agent(model=old_model, tools=[], middleware=[DurableContextMiddleware(task_continuity_enabled=True)], state_schema=ThreadState, checkpointer=saver)
    old_agent.invoke(
        {
            "messages": [HumanMessage(content="first")],
            "summary_text": "kept summary",
            "task_notes": {"next": {"content": "first-private-note", "source_ids": [], "authority": "model_report"}},
        },
        config,
    )
    old_agent.invoke(
        {
            "messages": [HumanMessage(content="second")],
            "task_notes": {"next": {"content": "second-private-note", "source_ids": [], "authority": "model_report"}},
        },
        config,
    )
    if history_blocks:
        history = old_agent.get_state(config).values["messages"]
        old_agent.update_state(config, {"messages": [message.model_copy(update={"content": [{"type": "text", "text": message.content}]}) for message in history if message.additional_kwargs.get("durable_context_data")]})
    saved = old_agent.get_state(config).values
    snapshot = deepcopy(saved["durable_context_snapshot"])
    old_updates = {message.id: message.content for message in saved["messages"] if message.additional_kwargs.get("durable_context_data")}
    assert "first-private-note" in snapshot["content"]
    assert any("second-private-note" in str(content) for content in old_updates.values())

    resumed_model = RecordingModel(responses=[AIMessage(content="resumed reply")] * 2)
    resumed = create_agent(model=resumed_model, tools=[], middleware=[DurableContextMiddleware(task_continuity_enabled=False)], state_schema=ThreadState, checkpointer=saver)
    resumed.invoke({"messages": [HumanMessage(content="resume without task notes")]}, config)
    result = resumed.invoke({"messages": [HumanMessage(content="keep task notes hidden")]}, config)

    for received in resumed_model.received[-2:]:
        visible = "\n".join(str(message.content) for message in received)
        assert "first-private-note" not in visible
        assert "second-private-note" not in visible
        assert "## Task working notes" not in visible
        assert "Task working notes are model reports" not in visible
        assert "kept summary" in visible
    assert result["durable_context_snapshot"] == snapshot
    assert result["task_notes"] == saved["task_notes"]
    assert {message.id: message.content for message in result["messages"] if message.id in old_updates} == old_updates


@pytest.mark.parametrize(
    ("setting", "heading"),
    [("inject_tool_artifacts", "## Available artifact handles"), ("task_continuity_enabled", "## Task working notes")],
)
def test_disabled_projection_preserves_summary_headings_without_a_section_digest(setting, heading):
    config = {"configurable": {"thread_id": setting}}
    saver = InMemorySaver()
    model = RecordingModel(responses=[AIMessage(content="recorded reply")] * 3)
    agent = create_agent(
        model=model,
        tools=[],
        middleware=[DurableContextMiddleware(**{setting: False})],
        state_schema=ThreadState,
        checkpointer=saver,
    )
    first = f"Planning summary\n\n{heading}\nFirst summary paragraph."
    second = f"Updated summary\n\n{heading}\nSecond summary paragraph."
    agent.invoke({"messages": [HumanMessage(content="first")], "summary_text": first}, config)
    agent.invoke({"messages": [HumanMessage(content="second")], "summary_text": second}, config)
    result = agent.invoke({"messages": [HumanMessage(content="resume")]}, config)

    visible = "\n".join(str(message.content) for message in model.received[-1])
    assert first in visible
    assert second in visible
    assert result["summary_text"] == second
    assert set(result["durable_context_snapshot"]["sections"]) == {"summary"}

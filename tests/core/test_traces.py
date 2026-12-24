"""Tests for run traces, timing, event coverage, and secret redaction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchestrator.core.engine import Orchestrator
from orchestrator.core.models import OrchestratorConfig, redact_secrets
from orchestrator.llm.client import FallbackLLMClient, RetryConfig
from orchestrator.llm.mock import MockProvider, make_tool_call_response
from orchestrator.llm.models import LLMTransientError, Message, ToolCall
from orchestrator.state.store import SQLiteStateStore
from orchestrator.tools import create_default_registry


def test_redact_secrets_masks_api_keys_and_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "my-super-secret-gemini-key")
    monkeypatch.setenv("GROQ_API_KEY", "my-super-secret-groq-key")

    raw = (
        "Failed with key=my-super-secret-gemini-key "
        "and my-super-secret-groq-key "
        "Authorization: Bearer abc.def.ghi "
        "x-goog-api-key: rawheader123 "
        "AIzaSyExampleKey1234567890 "
        "gsk_ExampleGroqKey1234567890"
    )
    redacted = redact_secrets(raw)

    assert "my-super-secret-gemini-key" not in redacted
    assert "my-super-secret-groq-key" not in redacted
    assert "abc.def.ghi" not in redacted
    assert "rawheader123" not in redacted
    assert "AIzaSyExampleKey1234567890" not in redacted
    assert "gsk_ExampleGroqKey1234567890" not in redacted
    assert "[REDACTED]" in redacted


def test_store_traces_redact_secrets_and_order_chronologically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "super-secret-123456")
    store = SQLiteStateStore(":memory:")
    try:
        store.create_run("r1", "Trace test")
        store.log_trace(
            "r1",
            task_id="t1",
            event_type="model_call",
            name="groq/openai/gpt-oss-120b",
            status="error",
            started_at="2026-01-01T00:00:02+00:00",
            duration_ms=120.5,
            tokens=0,
            summary="error using super-secret-123456",
        )
        store.log_trace(
            "r1",
            task_id="t1",
            event_type="tool_call",
            name="calculator",
            status="ok",
            started_at="2026-01-01T00:00:01+00:00",
            duration_ms=2.3,
            tokens=0,
            summary="42",
        )

        traces = store.get_traces("r1")
        assert [t.event_type for t in traces] == ["tool_call", "model_call"]
        assert "super-secret-123456" not in traces[1].summary
        assert "[REDACTED]" in traces[1].summary
        assert traces[1].duration_ms == 120.5
    finally:
        store.close()


def test_fallback_client_emits_model_retry_and_fallback_events() -> None:
    events: list[dict[str, object]] = []
    gemini = MockProvider(
        [
            LLMTransientError("503 down", provider="gemini", status_code=503),
            LLMTransientError("503 still down", provider="gemini", status_code=503),
        ],
        name="gemini",
        model="gemini-3.5-flash-lite",
    )
    groq = MockProvider(["recovered via groq"], name="groq", model="openai/gpt-oss-120b")

    client = FallbackLLMClient(
        [gemini, groq],
        retry_config=RetryConfig(max_retries=1, base_delay=0.05, jitter=False),
        sleep_fn=lambda _: None,
        on_event=events.append,
    )
    resp = client.generate([Message(role="user", content="hi")])

    assert resp.provider == "groq"
    types = [e["event_type"] for e in events]
    assert types == ["model_call", "retry", "model_call", "fallback", "model_call"]
    assert events[-1]["status"] == "ok"
    assert events[-1]["tokens"] == 15
    assert events[-1]["started_at"]


def test_orchestrator_saves_all_trace_event_types_end_to_end(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    store = SQLiteStateStore(":memory:")

    plan_json = json.dumps(
        {
            "tasks": [
                {
                    "id": "t1",
                    "title": "Compute and save",
                    "description": "Compute 6*7 and save result.txt",
                    "acceptance_criteria": "result.txt exists and contains 42",
                }
            ]
        }
    )
    fail_review = json.dumps({"passed": False, "score": 3, "feedback": "Add context."})
    pass_review = json.dumps({"passed": True, "score": 9, "feedback": "Looks great."})

    # Primary Gemini fails during planning to trigger retry + fallback, then handles subsequent turns.
    primary = MockProvider(
        [
            LLMTransientError("503 transient", provider="gemini", status_code=503),
            LLMTransientError("503 transient", provider="gemini", status_code=503),
            make_tool_call_response(
                [ToolCall(id="c1", name="calculator", arguments={"expression": "6 * 7"})]
            ),
            make_tool_call_response(
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "result.txt", "content": "42"},
                    )
                ]
            ),
            "42",
            fail_review,
            "The answer to 6 * 7 is 42, saved to result.txt.",
            pass_review,
        ],
        name="gemini",
        model="gemini-3.5-flash-lite",
    )
    fallback = MockProvider(
        [plan_json],
        name="groq",
        model="openai/gpt-oss-120b",
    )
    llm_client = FallbackLLMClient(
        [primary, fallback],
        retry_config=RetryConfig(max_retries=1, base_delay=0.01, jitter=False),
        sleep_fn=lambda _: None,
    )

    orch = Orchestrator(
        llm_client=llm_client,
        tool_registry=create_default_registry(workspace_dir=workspace),
        state_store=store,
        workspace_dir=workspace,
        config=OrchestratorConfig(enable_critic=True, require_write_approval=True),
        interactive_approval=lambda path, content: True,
    )
    run_record = orch.run("Compute 6*7 and save result.txt")
    assert run_record.status == "completed"

    traces = store.get_traces(run_record.id)
    event_types = {t.event_type for t in traces}
    assert event_types == {
        "model_call",
        "tool_call",
        "retry",
        "fallback",
        "critic_review",
        "approval",
    }
    assert all(t.started_at for t in traces)
    assert any(t.tokens > 0 for t in traces if t.event_type == "model_call")
    store.close()

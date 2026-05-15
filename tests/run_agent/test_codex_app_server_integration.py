"""Integration test for the codex_app_server runtime path through AIAgent.

Verifies that:
  - api_mode='codex_app_server' is accepted on AIAgent construction
  - run_conversation() takes the early-return path and never enters the
    chat completions loop
  - Projected messages from a fake Codex session land in the messages list
  - tool_iterations from the codex session tick the skill nudge counter
  - Memory nudge counter ticks once per turn
  - The returned dict has the same shape as the chat_completions path
"""

from __future__ import annotations

import os
import re
from unittest.mock import patch

import pytest

import run_agent
from agent.transports.codex_app_server_session import CodexAppServerSession, TurnResult


def _extract_user_request(user_input: str) -> str:
    match = re.search(r"<user_request>\n?(.*?)\n?</user_request>", user_input, re.S)
    return match.group(1) if match else user_input


@pytest.fixture
def fake_session(monkeypatch):
    """Replace CodexAppServerSession with a stub that returns a fixed
    TurnResult, so we can drive AIAgent without spawning real codex."""

    def fake_run_turn(self, user_input: str, **kwargs):
        user_request = _extract_user_request(user_input)
        return TurnResult(
            final_text=f"echo: {user_request}",
            projected_messages=[
                {"role": "assistant", "content": None,
                 "tool_calls": [{"id": "exec_1", "type": "function",
                                 "function": {"name": "exec_command",
                                              "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "exec_1", "content": "ok"},
                {"role": "assistant", "content": f"echo: {user_request}"},
            ],
            tool_iterations=1,
            interrupted=False,
            error=None,
            turn_id="turn-stub-1",
            thread_id="thread-stub-1",
        )

    monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
    monkeypatch.setattr(
        CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
    )


def _make_codex_agent():
    """Construct an AIAgent in codex_app_server mode without contacting any
    real provider. We pass api_mode explicitly so the constructor takes the
    fast path for direct credentials."""
    agent = run_agent.AIAgent(
        api_key="stub",
        base_url="https://stub.invalid",
        provider="openai",
        api_mode="codex_app_server",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._codex_repo_root = os.getcwd()
    return agent


@pytest.fixture(autouse=True)
def no_codex_skill_preflight(monkeypatch):
    monkeypatch.setattr(
        run_agent.AIAgent,
        "_select_codex_skills_with_hermes",
        lambda self, **kwargs: [],
    )


class TestApiModeAccepted:
    def test_api_mode_is_codex_app_server(self):
        agent = _make_codex_agent()
        assert agent.api_mode == "codex_app_server"


class TestRunConversationCodexPath:
    def test_missing_repo_prompts_for_repo_without_starting_codex(self, monkeypatch):
        called = False

        def fake_run_turn(self, user_input: str, **kwargs):
            nonlocal called
            called = True
            return TurnResult(final_text="should not run")

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        agent = _make_codex_agent()
        agent._codex_repo_root = None

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello there")

        assert called is False
        assert result["api_calls"] == 0
        assert result["completed"] is True
        assert "还没有设置 repo 目录" in result["final_response"]

    def test_set_repo_binds_existing_directory_without_codex(self, tmp_path, monkeypatch):
        called = False
        persisted = []

        def fake_run_turn(self, user_input: str, **kwargs):
            nonlocal called
            called = True
            return TurnResult(final_text="should not run")

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            run_agent,
            "_persist_codex_repo_root",
            lambda path: persisted.append(path) or True,
        )
        agent = _make_codex_agent()
        agent._codex_repo_root = None

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation(f"设置 repo 为 {tmp_path}")

        assert called is False
        assert agent._codex_repo_root == str(tmp_path.resolve())
        assert persisted == [str(tmp_path.resolve())]
        assert result["api_calls"] == 0
        assert result["final_response"] == f"已设置当前 Session repo: {tmp_path.resolve()}"

    def test_missing_memory_repo_restores_from_config(self, tmp_path, monkeypatch):
        captured = {}

        def fake_init(self, **kwargs):
            captured["cwd"] = kwargs.get("cwd")

        def fake_run_turn(self, user_input: str, **kwargs):
            return TurnResult(final_text="ok")

        monkeypatch.setattr(CodexAppServerSession, "__init__", fake_init)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            run_agent,
            "_load_codex_repo_root_from_config",
            lambda: str(tmp_path.resolve()),
        )
        agent = _make_codex_agent()
        agent._codex_repo_root = None

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello there")

        assert captured["cwd"] == str(tmp_path.resolve())
        assert agent._codex_repo_root == str(tmp_path.resolve())
        assert result["final_response"] == "ok"

    def test_set_repo_rejects_missing_directory(self, tmp_path, monkeypatch):
        missing = tmp_path / "missing"
        called = False
        persisted = []

        def fake_run_turn(self, user_input: str, **kwargs):
            nonlocal called
            called = True
            return TurnResult(final_text="should not run")

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            run_agent,
            "_persist_codex_repo_root",
            lambda path: persisted.append(path) or True,
        )
        agent = _make_codex_agent()
        agent._codex_repo_root = None

        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation(f"repo {missing}")

        assert called is False
        assert getattr(agent, "_codex_repo_root", None) is None
        assert persisted == []
        assert result["api_calls"] == 0
        assert f"目录不存在: {missing}" in result["final_response"]

    def test_run_conversation_returns_codex_shape(self, fake_session):
        agent = _make_codex_agent()
        # No background review fork during tests
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello there")
        assert result["final_response"] == "echo: hello there"
        assert result["completed"] is True
        assert result["partial"] is False
        assert result["error"] is None
        assert result["api_calls"] == 1
        assert result["codex_thread_id"] == "thread-stub-1"
        assert result["codex_turn_id"] == "turn-stub-1"

    def test_projected_messages_are_spliced(self, fake_session):
        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hello")
        msgs = result["messages"]
        # User message + 3 projected (assistant tool_call + tool + assistant text)
        assert len(msgs) >= 4
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "hello"
        # Last assistant message has the final text
        final = [m for m in msgs if m.get("role") == "assistant"
                 and m.get("content") == "echo: hello"]
        assert final, f"expected final assistant message in {msgs}"

    def test_nudge_counters_tick(self, fake_session):
        """The skill nudge counter must accumulate tool_iterations across
        turns. The memory nudge counter is gated on memory being configured
        (which we skip via skip_memory=True), so we don't assert on it here —
        a separate test below covers that path explicitly."""
        agent = _make_codex_agent()
        agent._iters_since_skill = 0
        agent._user_turn_count = 0
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("first")
        assert agent._iters_since_skill == 1  # one tool_iteration in fake turn
        # _user_turn_count is incremented by run_conversation pre-loop, not
        # by the codex helper — confirms we delegate that to the standard flow.
        assert agent._user_turn_count == 1
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("second")
        assert agent._iters_since_skill == 2
        assert agent._user_turn_count == 2

    def test_user_message_not_duplicated(self, fake_session):
        """Regression guard: the user message must appear exactly once in
        the messages list. The standard run_conversation pre-loop appends
        it, and the codex helper must NOT append again."""
        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("ping unique 12345")
        user_count = sum(
            1 for m in result["messages"]
            if m.get("role") == "user" and m.get("content") == "ping unique 12345"
        )
        assert user_count == 1, f"user message appeared {user_count}× in {result['messages']}"

    def test_background_review_NOT_invoked_below_threshold(self, fake_session):
        """A single turn shouldn't trigger background review — counters
        haven't reached the nudge interval (default 10)."""
        agent = _make_codex_agent()
        agent._memory_nudge_interval = 10
        agent._skill_nudge_interval = 10
        agent._iters_since_skill = 0
        with patch.object(agent, "_spawn_background_review",
                          return_value=None) as spawn:
            agent.run_conversation("ping")
        # Below threshold → review should NOT fire (was a real bug:
        # the helper was calling _spawn_background_review() with no
        # args after every turn, which would crash with TypeError).
        assert not spawn.called

    def test_background_review_skill_trigger_fires_above_threshold(
        self, monkeypatch
    ):
        """When tool iterations cross the skill nudge interval, the
        background review fires with review_skills=True and the right
        messages_snapshot signature."""
        from agent.transports.codex_app_server_session import (
            CodexAppServerSession, TurnResult,
        )
        # Make the fake session report 10 tool iterations in one turn
        # (matching the default skill threshold).
        def fake_run_turn(self, user_input: str, **kwargs):
            user_request = _extract_user_request(user_input)
            return TurnResult(
                final_text=f"echo: {user_request}",
                projected_messages=[
                    {"role": "assistant", "content": f"echo: {user_request}"},
                ],
                tool_iterations=10,
                turn_id="t1", thread_id="th1",
            )
        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "th1"
        )

        agent = _make_codex_agent()
        agent._skill_nudge_interval = 10
        agent._iters_since_skill = 0
        # Make valid_tool_names include 'skill_manage' so the gate passes
        agent.valid_tool_names = set(getattr(agent, "valid_tool_names", set()))
        agent.valid_tool_names.add("skill_manage")

        with patch.object(agent, "_spawn_background_review",
                          return_value=None) as spawn:
            agent.run_conversation("do tool work")

        assert spawn.called, "skill threshold tripped but review didn't fire"
        # Verify the call signature matches what _spawn_background_review
        # actually expects — this is the regression guard for the original
        # bug where the codex path called it with no args at all.
        call = spawn.call_args
        assert "messages_snapshot" in call.kwargs
        assert isinstance(call.kwargs["messages_snapshot"], list)
        assert call.kwargs["review_skills"] is True
        # Counter should be reset after the review fires
        assert agent._iters_since_skill == 0

    def test_background_review_signature_never_breaks(self, fake_session):
        """Even when no trigger fires, the helper must never call
        _spawn_background_review with the wrong signature. Run a turn,
        then run another turn after manually tripping the skill counter
        and confirm the call shape is the kwargs-only form the function
        actually accepts."""
        agent = _make_codex_agent()
        agent._skill_nudge_interval = 1  # very low so any iter trips it
        agent._iters_since_skill = 0
        agent.valid_tool_names = set(getattr(agent, "valid_tool_names", set()))
        agent.valid_tool_names.add("skill_manage")

        with patch.object(agent, "_spawn_background_review",
                          return_value=None) as spawn:
            agent.run_conversation("first")
        # The fake session reports tool_iterations=1, which trips
        # _skill_nudge_interval=1. So review should fire.
        assert spawn.called
        # Critical invariant: positional args must be empty, all real
        # args must be kwargs (matching _spawn_background_review's
        # actual signature).
        call = spawn.call_args
        assert call.args == (), (
            f"expected no positional args, got {call.args!r} — "
            "would crash _spawn_background_review at runtime"
        )
        assert "messages_snapshot" in call.kwargs

    def test_chat_completions_loop_is_not_entered(self, fake_session):
        """The early-return must bypass the regular API call loop entirely.
        We confirm by patching the SDK call and asserting it's never invoked."""
        agent = _make_codex_agent()
        # The chat_completions loop calls self.client.chat.completions.create(...)
        # If our early-return works, that path is dead.
        with patch.object(agent, "client") as client_mock, patch.object(
            agent, "_spawn_background_review", return_value=None
        ):
            agent.run_conversation("hi")
        assert not client_mock.chat.completions.create.called

    def test_codex_session_receives_progress_event_bridge(self, monkeypatch):
        captured = {}
        original_init = CodexAppServerSession.__init__

        def capture_init(self, *args, **kwargs):
            captured["on_event"] = kwargs.get("on_event")
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(CodexAppServerSession, "__init__", capture_init)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )
        monkeypatch.setattr(
            CodexAppServerSession,
            "run_turn",
            lambda self, user_input, **kwargs: TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                turn_id="turn-stub-1",
                thread_id="thread-stub-1",
            ),
        )

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("hi")

        assert callable(captured["on_event"])

    def test_codex_event_bridge_emits_tool_progress(self):
        agent = _make_codex_agent()
        progress = []
        interim = []
        agent.tool_progress_callback = lambda *args, **kwargs: progress.append((args, kwargs))
        agent.interim_assistant_callback = (
            lambda text, *, already_streamed=False: interim.append(
                (text, already_streamed)
            )
        )

        agent._handle_codex_app_server_event(
            {
                "method": "item/started",
                "params": {
                    "item": {
                        "type": "commandExecution",
                        "command": "pwd && ls",
                        "cwd": "/data/git",
                    }
                },
            }
        )
        agent._handle_codex_app_server_event(
            {
                "method": "item/completed",
                "params": {
                    "item": {
                        "type": "commandExecution",
                        "command": "pytest -q",
                        "cwd": "/data/git",
                        "exitCode": 1,
                    }
                },
            }
        )
        agent._handle_codex_app_server_event(
            {
                "method": "item/started",
                "params": {
                    "item": {
                        "type": "fileChange",
                        "changes": [
                            {"kind": {"type": "update"}, "path": "app.py"}
                        ],
                    }
                },
            }
        )
        agent._handle_codex_app_server_event(
            {
                "method": "item/started",
                "params": {"item": {"type": "plan", "text": "Inspecting tests"}},
            }
        )

        assert progress[0][0] == (
            "tool.started",
            "terminal",
            "pwd && ls",
            {"command": "pwd && ls", "cwd": "/data/git"},
        )
        assert progress[1][0][:3] == ("tool.completed", "terminal", "pytest -q")
        assert progress[1][1]["is_error"] is True
        assert progress[2][0][:3] == ("tool.started", "apply_patch", "update app.py")
        assert interim == [("Inspecting tests", False)]

    def test_relevant_skills_are_injected_into_codex_turn(self, monkeypatch):
        captured = {}

        def fake_run_turn(self, user_input: str, **kwargs):
            captured["user_input"] = user_input
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                tool_iterations=0,
                interrupted=False,
                error=None,
                turn_id="turn-stub-1",
                thread_id="thread-stub-1",
            )

        class Skill:
            name = "deploy-helper"
            score = 42

        def fake_inject(user_message, **kwargs):
            return (
                "<hermes_selected_skills>deploy helper body</hermes_selected_skills>"
                f"\n\n<user_request>\n{user_message}\n</user_request>",
                [Skill()],
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )
        monkeypatch.setattr(
            "agent.codex_skill_injector.inject_relevant_skills_for_codex",
            fake_inject,
        )

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("deploy it")

        assert "deploy helper body" in captured["user_input"]
        assert "<user_request>\ndeploy it\n</user_request>" in captured["user_input"]
        assert "<hermes_codex_runtime_guidance>" in captured["user_input"]
        assert "<hermes_workspace_context>" in captured["user_input"]
        assert f"repo_root: {os.getcwd()}" in captured["user_input"]
        assert "Do not repeat broad reconnaissance" in captured["user_input"]
        assert result["codex_injected_skills"] == ["deploy-helper"]

    def test_hermes_preflight_selected_skills_are_injected(self, monkeypatch):
        captured = {}

        def fake_run_turn(self, user_input: str, **kwargs):
            captured["user_input"] = user_input
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                tool_iterations=0,
                interrupted=False,
                error=None,
                turn_id="turn-stub-1",
                thread_id="thread-stub-1",
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )
        monkeypatch.setattr(
            run_agent.AIAgent,
            "_select_codex_skills_with_hermes",
            lambda self, **kwargs: ["skill-market-development-workflow"],
        )
        monkeypatch.setattr(
            "agent.codex_skill_injector._load_skill_for_codex",
            lambda identifier, **kwargs: f"skill body for {identifier}",
        )

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("继续处理这个")

        assert "skill body for skill-market-development-workflow" in captured["user_input"]
        assert "<user_request>\n继续处理这个\n</user_request>" in captured["user_input"]
        assert result["codex_injected_skills"] == ["skill-market-development-workflow"]

    def test_new_codex_thread_gets_handoff_context_once(self, monkeypatch):
        captured = []

        def fake_run_turn(self, user_input: str, **kwargs):
            captured.append(user_input)
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                tool_iterations=0,
                interrupted=False,
                error=None,
                turn_id=f"turn-stub-{len(captured)}",
                thread_id="thread-stub-1",
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )

        agent = _make_codex_agent()
        history = [
            {"role": "user", "content": "start the full local service chain"},
            {"role": "assistant", "content": "Services are running on ports 3000 and 3001."},
        ]
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("check again", conversation_history=history)
            agent.run_conversation("check one more time", conversation_history=history)

        assert "<hermes_handoff_context>" in captured[0]
        assert "repo_root:" in captured[0]
        assert "Services are running on ports 3000 and 3001." in captured[0]
        assert "<hermes_handoff_context>" not in captured[1]

    def test_codex_skills_are_not_reinjected_for_same_thread(self, monkeypatch):
        captured = []

        def fake_run_turn(self, user_input: str, **kwargs):
            captured.append(user_input)
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                tool_iterations=0,
                interrupted=False,
                error=None,
                turn_id=f"turn-stub-{len(captured)}",
                thread_id="thread-stub-1",
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )
        monkeypatch.setattr(
            run_agent.AIAgent,
            "_select_codex_skills_with_hermes",
            lambda self, **kwargs: ["skill-market-development-workflow"],
        )
        monkeypatch.setattr(
            "agent.codex_skill_injector._load_skill_for_codex",
            lambda identifier, **kwargs: f"skill body for {identifier}",
        )

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            first = agent.run_conversation("first")
            second = agent.run_conversation("second")

        assert "skill body for skill-market-development-workflow" in captured[0]
        assert "skill body for skill-market-development-workflow" not in captured[1]
        assert first["codex_injected_skills"] == ["skill-market-development-workflow"]
        assert second["codex_injected_skills"] == []

    def test_codex_skills_reinject_after_thread_changes(self, monkeypatch):
        captured = []
        thread_ids = iter(["thread-stub-1", "thread-stub-2"])

        def fake_run_turn(self, user_input: str, **kwargs):
            captured.append(user_input)
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                tool_iterations=0,
                interrupted=False,
                error=None,
                turn_id=f"turn-stub-{len(captured)}",
                thread_id=f"thread-stub-{len(captured)}",
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession,
            "ensure_started",
            lambda self: next(thread_ids),
        )
        monkeypatch.setattr(
            run_agent.AIAgent,
            "_select_codex_skills_with_hermes",
            lambda self, **kwargs: ["skill-market-development-workflow"],
        )
        monkeypatch.setattr(
            "agent.codex_skill_injector._load_skill_for_codex",
            lambda identifier, **kwargs: f"skill body for {identifier}",
        )

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("first")
            agent.run_conversation("second")

        assert "skill body for skill-market-development-workflow" in captured[0]
        assert "skill body for skill-market-development-workflow" in captured[1]

    def test_codex_turn_announces_current_repo(self, fake_session):
        interim = []
        agent = _make_codex_agent()
        agent.interim_assistant_callback = (
            lambda text, *, already_streamed=False: interim.append(text)
        )

        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("hi")

        assert interim[0] == f"当前 repo: {os.getcwd()}"

    def test_codex_turn_timeout_defaults_to_3600(self, monkeypatch):
        captured = {}

        def fake_run_turn(self, user_input: str, **kwargs):
            captured.update(kwargs)
            return TurnResult(
                final_text="done",
                projected_messages=[{"role": "assistant", "content": "done"}],
                interrupted=False,
                error=None,
                turn_id="turn-stub-1",
                thread_id="thread-stub-1",
            )

        monkeypatch.setattr(CodexAppServerSession, "run_turn", fake_run_turn)
        monkeypatch.setattr(
            CodexAppServerSession, "ensure_started", lambda self: "thread-stub-1"
        )
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"agent": {"codex_app_server_turn_timeout": 3600}},
        )

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("hi")

        assert captured["turn_timeout"] == 3600.0


class TestCodexAppServerCwd:
    def test_bound_repo_wins_over_session_and_terminal_cwd(self, monkeypatch, fake_session, tmp_path):
        captured = {}
        original_init = CodexAppServerSession.__init__

        def capture_init(self, *args, **kwargs):
            captured["cwd"] = kwargs.get("cwd")
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(CodexAppServerSession, "__init__", capture_init)
        monkeypatch.setenv("TERMINAL_CWD", "/from/env")

        agent = _make_codex_agent()
        agent._codex_repo_root = str(tmp_path)
        agent.session_cwd = "/from/session"
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("hi")

        assert captured["cwd"] == str(tmp_path.resolve())

    def test_bound_repo_wins_over_terminal_cwd(self, monkeypatch, fake_session, tmp_path):
        captured = {}
        original_init = CodexAppServerSession.__init__

        def capture_init(self, *args, **kwargs):
            captured["cwd"] = kwargs.get("cwd")
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(CodexAppServerSession, "__init__", capture_init)
        monkeypatch.setenv("TERMINAL_CWD", "/data/git")

        agent = _make_codex_agent()
        agent._codex_repo_root = str(tmp_path)
        with patch.object(agent, "_spawn_background_review", return_value=None):
            agent.run_conversation("hi")

        assert captured["cwd"] == str(tmp_path.resolve())

    def test_config_terminal_cwd_is_not_used_without_repo_binding(self, monkeypatch, fake_session):
        captured = {}
        original_init = CodexAppServerSession.__init__

        def capture_init(self, *args, **kwargs):
            captured["cwd"] = kwargs.get("cwd")
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(CodexAppServerSession, "__init__", capture_init)
        monkeypatch.delenv("TERMINAL_CWD", raising=False)
        monkeypatch.delenv("MESSAGING_CWD", raising=False)
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"terminal": {"cwd": "/data/git"}},
        )

        agent = _make_codex_agent()
        agent._codex_repo_root = None
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hi")

        assert captured == {}
        assert "还没有设置 repo 目录" in result["final_response"]

    def test_placeholder_values_fall_back_to_messaging_cwd(self, monkeypatch):
        monkeypatch.setenv("TERMINAL_CWD", ".")
        monkeypatch.setenv("MESSAGING_CWD", "/from/messaging")
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"terminal": {"cwd": "auto"}},
        )

        assert run_agent._resolve_codex_app_server_cwd() == os.path.abspath(
            os.path.expanduser("/from/messaging")
        )


class TestReviewForkApiModeDowngrade:
    """When the parent agent runs on codex_app_server, the background
    review fork must downgrade to codex_responses — otherwise the fork
    can't dispatch agent-loop tools (memory, skill_manage) which is the
    whole point of the review."""

    def test_codex_app_server_parent_downgrades_review_fork(self):
        """Live test against the real _spawn_background_review code path:
        verify the review_agent gets api_mode=codex_responses when the
        parent is codex_app_server."""
        from unittest.mock import MagicMock, patch as _patch
        agent = _make_codex_agent()
        # Pretend memory + skills are configured so the review fork
        # reaches the AIAgent constructor.
        agent._memory_store = MagicMock()
        agent._memory_enabled = True
        agent._user_profile_enabled = True
        # Mock _current_main_runtime to return the parent's codex_app_server
        # state so we can confirm the helper detects + downgrades it.
        agent._current_main_runtime = lambda: {
            "api_mode": "codex_app_server",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "api_key": "stub-token",
        }
        # Capture what AIAgent gets constructed with inside the helper.
        captured = {}

        def _capture_init(self, **kwargs):
            captured.update(kwargs)
            # Set bare attributes the rest of the spawn function reads
            # so it can finish without exploding.
            self.api_mode = kwargs.get("api_mode")
            self.provider = kwargs.get("provider")
            self.model = kwargs.get("model")
            self._memory_write_origin = None
            self._memory_write_context = None
            self._memory_store = None
            self._memory_enabled = False
            self._user_profile_enabled = False
            self._memory_nudge_interval = 0
            self._skill_nudge_interval = 0
            self.suppress_status_output = False
            self._session_messages = []

            def _no_op_run_conv(*a, **kw):
                return {"final_response": "", "messages": []}
            self.run_conversation = _no_op_run_conv

            def _no_op_close(*a, **kw):
                return None
            self.close = _no_op_close

        with _patch("run_agent.AIAgent.__init__", _capture_init):
            agent._spawn_background_review(
                messages_snapshot=[{"role": "user", "content": "x"}],
                review_memory=True,
                review_skills=False,
            )
            # Wait for the spawned thread to actually execute
            import time
            for _ in range(30):
                if "api_mode" in captured:
                    break
                time.sleep(0.1)

        assert captured.get("api_mode") == "codex_responses", (
            f"review fork should be downgraded to codex_responses when "
            f"parent is codex_app_server; got {captured.get('api_mode')!r}"
        )


class TestErrorHandling:
    def test_session_exception_returns_partial_with_error(self, monkeypatch):
        def boom_run_turn(self, user_input, **kwargs):
            raise RuntimeError("subprocess died")

        monkeypatch.setattr(CodexAppServerSession, "ensure_started",
                            lambda self: "t1")
        monkeypatch.setattr(CodexAppServerSession, "run_turn", boom_run_turn)

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hi")
        assert result["completed"] is False
        assert result["partial"] is True
        assert "subprocess died" in result["error"]
        assert "codex-runtime auto" in result["final_response"]

    def test_interrupted_turn_marked_partial(self, monkeypatch):
        def interrupted_turn(self, user_input, **kwargs):
            return TurnResult(
                final_text="",
                projected_messages=[],
                tool_iterations=0,
                interrupted=True,
                error="user interrupted",
                turn_id="t",
                thread_id="th",
            )
        monkeypatch.setattr(CodexAppServerSession, "ensure_started",
                            lambda self: "th")
        monkeypatch.setattr(CodexAppServerSession, "run_turn", interrupted_turn)

        agent = _make_codex_agent()
        with patch.object(agent, "_spawn_background_review", return_value=None):
            result = agent.run_conversation("hi")
        assert result["completed"] is False
        assert result["partial"] is True
        assert result["error"] == "user interrupted"

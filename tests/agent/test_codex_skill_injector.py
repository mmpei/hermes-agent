from __future__ import annotations

import json

from agent.codex_skill_injector import (
    inject_relevant_skills_for_codex,
    inject_selected_skills_for_codex,
)


def test_injects_matching_skill_content(monkeypatch):
    monkeypatch.setattr(
        "agent.codex_skill_injector._list_skill_candidates",
        lambda: [
            {
                "identifier": "deploy-helper",
                "name": "deploy-helper",
                "description": "Deploy and test services.",
                "category": "devops",
                "tags": [],
            },
            {
                "identifier": "unrelated-writing",
                "name": "unrelated-writing",
                "description": "Write poems.",
                "category": "creative",
                "tags": [],
            },
        ],
    )

    def fake_load(identifier, *, task_id=None):
        assert identifier == "deploy-helper"
        return (
            {
                "success": True,
                "name": "deploy-helper",
                "content": "---\nname: deploy-helper\n---\nRun pytest before deploy.",
            },
            None,
            "deploy-helper",
        )

    monkeypatch.setattr("agent.skill_commands._load_skill_payload", fake_load)
    monkeypatch.setattr(
        "agent.skill_commands._build_skill_message",
        lambda loaded, skill_dir, note, **kwargs: (
            f"{note}\n{loaded['content']}\n{kwargs.get('runtime_note', '')}"
        ),
    )

    message, selected = inject_relevant_skills_for_codex(
        "帮我 deploy 并 test 这个服务",
        task_id="task-1",
    )

    assert [s.name for s in selected] == ["deploy-helper"]
    assert "<hermes_selected_skills>" in message
    assert "Run pytest before deploy." in message
    assert "帮我 deploy 并 test 这个服务" in message


def test_returns_original_message_when_no_skill_matches(monkeypatch):
    monkeypatch.setattr(
        "agent.codex_skill_injector._list_skill_candidates",
        lambda: [
            {
                "identifier": "poetry",
                "name": "poetry",
                "description": "Write poems.",
                "category": "creative",
                "tags": [],
            }
        ],
    )

    message, selected = inject_relevant_skills_for_codex("what is 2 plus 2")

    assert message == "what is 2 plus 2"
    assert selected == []


def test_injects_explicitly_selected_skills(monkeypatch):
    monkeypatch.setattr(
        "agent.codex_skill_injector._load_skill_for_codex",
        lambda identifier, **kwargs: f"body for {identifier}",
    )

    message, selected = inject_selected_skills_for_codex(
        "继续处理这个",
        ["skill-market-development-workflow", "skill-market-development-workflow"],
    )

    assert [s.name for s in selected] == ["skill-market-development-workflow"]
    assert "body for skill-market-development-workflow" in message
    assert "<user_request>\n继续处理这个\n</user_request>" in message


def test_chinese_coding_keywords_can_select_english_skill(monkeypatch):
    monkeypatch.setattr(
        "agent.codex_skill_injector._list_skill_candidates",
        lambda: [
            {
                "identifier": "service-deploy",
                "name": "service-deploy",
                "description": "Deploy and test backend services.",
                "category": "devops",
                "tags": [],
            }
        ],
    )
    monkeypatch.setattr(
        "agent.skill_commands._load_skill_payload",
        lambda identifier, task_id=None: (
            {"success": True, "name": identifier, "content": "deploy body"},
            None,
            identifier,
        ),
    )
    monkeypatch.setattr(
        "agent.skill_commands._build_skill_message",
        lambda loaded, skill_dir, note, **kwargs: loaded["content"],
    )

    message, selected = inject_relevant_skills_for_codex("帮我发布并测试服务")

    assert [s.name for s in selected] == ["service-deploy"]
    assert "deploy body" in message


def test_truncates_loaded_skill(monkeypatch):
    monkeypatch.setattr(
        "agent.codex_skill_injector._list_skill_candidates",
        lambda: [
            {
                "identifier": "python-testing",
                "name": "python-testing",
                "description": "Python testing workflow.",
                "category": "software-development",
                "tags": [],
            }
        ],
    )
    monkeypatch.setattr(
        "agent.skill_commands._load_skill_payload",
        lambda identifier, task_id=None: (
            {"success": True, "name": identifier, "content": "x" * 500},
            None,
            identifier,
        ),
    )
    monkeypatch.setattr(
        "agent.skill_commands._build_skill_message",
        lambda loaded, skill_dir, note, **kwargs: loaded["content"],
    )

    message, selected = inject_relevant_skills_for_codex(
        "python test",
        max_chars_per_skill=120,
        max_total_chars=120,
    )

    assert selected
    assert "truncated skill content" in message
    assert len(selected[0].content) <= 120


def test_skill_name_is_json_escaped(monkeypatch):
    monkeypatch.setattr(
        "agent.codex_skill_injector._list_skill_candidates",
        lambda: [
            {
                "identifier": 'deploy"helper',
                "name": 'deploy"helper',
                "description": "Deploy helper.",
                "category": "devops",
                "tags": [],
            }
        ],
    )
    monkeypatch.setattr(
        "agent.skill_commands._load_skill_payload",
        lambda identifier, task_id=None: (
            {"success": True, "name": identifier, "content": "body"},
            None,
            identifier,
        ),
    )
    monkeypatch.setattr(
        "agent.skill_commands._build_skill_message",
        lambda loaded, skill_dir, note, **kwargs: "body",
    )

    message, _selected = inject_relevant_skills_for_codex("deploy this")
    escaped = json.dumps('deploy"helper', ensure_ascii=False)

    assert f"<skill name={escaped}" in message


def test_generic_continue_does_not_inherit_unrelated_history(monkeypatch):
    monkeypatch.setattr(
        "agent.codex_skill_injector._list_skill_candidates",
        lambda: [
            {
                "identifier": "songwriting-and-ai-music",
                "name": "songwriting-and-ai-music",
                "description": "Compose songs and generate music.",
                "category": "creative",
                "tags": ["music"],
            },
            {
                "identifier": "kanban-orchestrator",
                "name": "kanban-orchestrator",
                "description": "Coordinate kanban workers.",
                "category": "productivity",
                "tags": ["kanban"],
            },
        ],
    )

    history = [
        {"role": "assistant", "content": "Use songwriting and kanban skills."},
        {"role": "user", "content": "old unrelated request"},
    ]

    message, selected = inject_relevant_skills_for_codex(
        "继续 服务现在异常的。",
        conversation_history=history,
    )

    assert message == "继续 服务现在异常的。"
    assert selected == []

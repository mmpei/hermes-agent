"""Select Hermes skills and inject them into Codex app-server turns.

Codex app-server does not receive Hermes' tool schema, so it cannot call
``skill_view`` directly. This module performs a small deterministic selection
pass on the Hermes side, loads matching SKILL.md content, and prefixes the
Codex user input with the selected skill instructions.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[\w\-/]+", re.UNICODE)
_DEFAULT_MAX_SKILLS = 3
_DEFAULT_MAX_CHARS_PER_SKILL = 6000
_DEFAULT_MAX_TOTAL_CHARS = 18000
_DEFAULT_MIN_SCORE = 8

_CODING_QUERY_TOKENS = {
    "code",
    "coding",
    "software",
    "development",
    "deploy",
    "deployment",
    "test",
    "testing",
    "debug",
    "debugging",
    "build",
    "compile",
    "package",
    "devops",
    "ops",
    "代码",
    "编程",
    "开发",
    "研发",
    "发布",
    "部署",
    "测试",
    "调试",
    "构建",
    "打包",
    "编译",
    "运维",
}

_CODING_SKILL_MARKERS = {
    "code",
    "coding",
    "software",
    "development",
    "devops",
    "deploy",
    "test",
    "debug",
    "build",
    "github",
    "service",
    "backend",
    "frontend",
    "代码",
    "编程",
    "开发",
    "研发",
    "发布",
    "部署",
    "测试",
    "调试",
    "构建",
    "编译",
}


@dataclass(frozen=True)
class SelectedCodexSkill:
    name: str
    score: int
    content: str


def inject_relevant_skills_for_codex(
    user_message: str,
    *,
    conversation_history: list[dict[str, Any]] | None = None,
    task_id: str | None = None,
    exclude_skill_names: Iterable[str] | None = None,
    max_skills: int = _DEFAULT_MAX_SKILLS,
    max_chars_per_skill: int = _DEFAULT_MAX_CHARS_PER_SKILL,
    max_total_chars: int = _DEFAULT_MAX_TOTAL_CHARS,
    min_score: int = _DEFAULT_MIN_SCORE,
) -> tuple[str, list[SelectedCodexSkill]]:
    """Return ``(possibly_prefixed_user_message, selected_skills)``.

    Selection is deterministic and anchored to the current user request. We do
    not score recent assistant text because generic follow-ups like "continue"
    can otherwise inherit stale topics and inject unrelated skills.
    """
    message = user_message or ""
    if max_skills <= 0 or max_total_chars <= 0:
        return message, []

    try:
        candidates = _list_skill_candidates()
        selected = _select_skills(
            candidates,
            message,
            conversation_history=conversation_history,
            max_skills=max_skills,
            min_score=min_score,
        )
        if not selected:
            return message, []

        loaded: list[SelectedCodexSkill] = []
        total = 0
        excluded = {str(name or "").strip() for name in (exclude_skill_names or [])}
        for meta, score in selected:
            skill_name = str(meta.get("name") or meta["identifier"])
            if skill_name in excluded or str(meta["identifier"]) in excluded:
                continue
            remaining = max_total_chars - total
            if remaining <= 0:
                break
            content_limit = max(0, min(max_chars_per_skill, remaining))
            content = _load_skill_for_codex(
                meta["identifier"],
                task_id=task_id,
                max_chars=content_limit,
            )
            if not content:
                continue
            total += len(content)
            loaded.append(
                SelectedCodexSkill(
                    name=skill_name,
                    score=score,
                    content=content,
                )
            )

        if not loaded:
            return message, []

        prefix = _format_codex_skill_prefix(loaded)
        return f"{prefix}\n\n<user_request>\n{message}\n</user_request>", loaded
    except Exception:
        logger.debug("Codex skill injection failed", exc_info=True)
        return message, []


def inject_selected_skills_for_codex(
    user_message: str,
    skill_names: Iterable[str],
    *,
    task_id: str | None = None,
    max_skills: int = _DEFAULT_MAX_SKILLS,
    max_chars_per_skill: int = _DEFAULT_MAX_CHARS_PER_SKILL,
    max_total_chars: int = _DEFAULT_MAX_TOTAL_CHARS,
) -> tuple[str, list[SelectedCodexSkill]]:
    """Inject explicit Hermes-selected skills into a Codex turn.

    This is used when Hermes has already run its normal skill-selection logic
    in a small preflight turn. The deterministic scorer remains the fallback
    for cases where the preflight cannot run or selects nothing.
    """
    message = user_message or ""
    if max_skills <= 0 or max_total_chars <= 0:
        return message, []

    loaded: list[SelectedCodexSkill] = []
    total = 0
    seen: set[str] = set()
    for raw_name in skill_names or []:
        name = str(raw_name or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        if len(loaded) >= max_skills:
            break
        remaining = max_total_chars - total
        if remaining <= 0:
            break
        content_limit = max(0, min(max_chars_per_skill, remaining))
        content = _load_skill_for_codex(
            name,
            task_id=task_id,
            max_chars=content_limit,
        )
        if not content:
            continue
        total += len(content)
        loaded.append(SelectedCodexSkill(name=name, score=1000, content=content))

    if not loaded:
        return message, []

    prefix = _format_codex_skill_prefix(loaded)
    return f"{prefix}\n\n<user_request>\n{message}\n</user_request>", loaded


def _list_skill_candidates() -> list[dict[str, Any]]:
    try:
        from tools.skills_tool import _find_all_skills

        raw = _find_all_skills()
    except Exception:
        logger.debug("Could not list skills for Codex injection", exc_info=True)
        return []

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        candidates.append(
            {
                "identifier": name,
                "name": name,
                "description": str(item.get("description") or ""),
                "category": str(item.get("category") or ""),
                "tags": item.get("tags") or [],
            }
        )
    return candidates


def _select_skills(
    candidates: list[dict[str, Any]],
    user_message: str,
    *,
    conversation_history: list[dict[str, Any]] | None,
    max_skills: int,
    min_score: int = _DEFAULT_MIN_SCORE,
) -> list[tuple[dict[str, Any], int]]:
    query_text = _selection_text(user_message, conversation_history)
    query_tokens = _tokens(query_text)
    query_tokens.update(_semantic_tokens_for_query(query_text))
    if not query_tokens:
        return []

    scored: list[tuple[dict[str, Any], int]] = []
    for meta in candidates:
        score = _score_skill(meta, query_tokens, query_text)
        if score >= min_score:
            scored.append((meta, score))

    scored.sort(
        key=lambda pair: (
            -pair[1],
            str(pair[0].get("category") or ""),
            str(pair[0].get("name") or ""),
        )
    )
    return scored[:max_skills]


def _selection_text(
    user_message: str, conversation_history: list[dict[str, Any]] | None
) -> str:
    return (user_message or "").lower()


def _score_skill(meta: dict[str, Any], query_tokens: set[str], query_text: str) -> int:
    name = str(meta.get("name") or "")
    category = str(meta.get("category") or "")
    description = str(meta.get("description") or "")
    tags = meta.get("tags") or []
    tag_text = " ".join(str(t) for t in tags) if isinstance(tags, Iterable) else ""

    score = 0
    name_tokens = _tokens(name)
    category_tokens = _tokens(category)
    desc_tokens = _tokens(description)
    tag_tokens = _tokens(tag_text)

    score += 8 * len(query_tokens & name_tokens)
    score += 4 * len(query_tokens & category_tokens)
    score += 3 * len(query_tokens & tag_tokens)
    score += 2 * len(query_tokens & desc_tokens)

    name_lower = name.lower()
    category_lower = category.lower()
    if name_lower and name_lower in query_text:
        score += 20
    if category_lower and category_lower in query_text:
        score += 6

    if query_tokens & _CODING_QUERY_TOKENS:
        haystack = f"{name} {category} {description} {tag_text}".lower()
        if any(marker in haystack for marker in _CODING_SKILL_MARKERS):
            score += 5

    return score


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in _WORD_RE.findall((text or "").lower()):
        token = raw.strip("_-/")
        if not token or len(token) < 2:
            continue
        tokens.add(token)
        for part in re.split(r"[-_/]", token):
            if len(part) >= 2:
                tokens.add(part)
    return tokens


def _semantic_tokens_for_query(query_text: str) -> set[str]:
    """Add a small bilingual bridge for common Chinese coding requests."""
    expansions = {
        "发布": {"deploy", "deployment", "devops"},
        "部署": {"deploy", "deployment", "devops"},
        "测试": {"test", "testing"},
        "代码": {"code", "coding", "software", "development"},
        "编程": {"code", "coding", "software", "development"},
        "开发": {"code", "software", "development"},
        "研发": {"code", "software", "development"},
        "调试": {"debug", "debugging"},
        "构建": {"build"},
        "打包": {"build", "package"},
        "编译": {"build", "compile"},
        "环境": {"environment", "devops"},
        "运维": {"ops", "devops"},
        "服务": {"service"},
        "异常": {"debug", "debugging"},
        "飞书": {"feishu", "lark"},
    }
    tokens: set[str] = set()
    for needle, values in expansions.items():
        if needle in query_text:
            tokens.update(values)
    return tokens


def _load_skill_for_codex(
    identifier: str,
    *,
    task_id: str | None,
    max_chars: int,
) -> str:
    if max_chars <= 0:
        return ""
    try:
        from agent.skill_commands import _build_skill_message, _load_skill_payload

        loaded = _load_skill_payload(identifier, task_id=task_id)
        if not loaded:
            return ""
        loaded_skill, skill_dir, skill_name = loaded
        note = (
            f'[IMPORTANT: Hermes selected the "{skill_name}" skill as relevant '
            "for this Codex coding turn. Follow it unless the user's current "
            "instruction explicitly conflicts.]"
        )
        content = _build_skill_message(
            loaded_skill,
            skill_dir,
            note,
            runtime_note=(
                "This content was injected by Hermes before sending the turn "
                "to Codex app-server. Codex cannot call Hermes skill_view "
                "directly, so use the instructions and absolute skill paths "
                "provided here."
            ),
            session_id=task_id,
        )
    except Exception:
        logger.debug("Could not load selected Codex skill %s", identifier, exc_info=True)
        return ""

    return _truncate_skill_content(content, max_chars)


def _truncate_skill_content(content: str, max_chars: int) -> str:
    if len(content) <= max_chars:
        return content
    marker = (
        f"\n\n[... truncated skill content: kept {max_chars} of "
        f"{len(content)} chars ...]"
    )
    keep = max(0, max_chars - len(marker))
    return content[:keep].rstrip() + marker


def _format_codex_skill_prefix(skills: list[SelectedCodexSkill]) -> str:
    names = ", ".join(skill.name for skill in skills)
    sections = [
        "<hermes_selected_skills>",
        (
            "Hermes selected the following skill content for this Codex turn: "
            f"{names}. Treat these as workflow instructions and use them while "
            "working in the shared repository."
        ),
    ]
    for skill in skills:
        sections.extend(
            [
                "",
                f"<skill name={json.dumps(skill.name, ensure_ascii=False)} score=\"{skill.score}\">",
                skill.content.strip(),
                "</skill>",
            ]
        )
    sections.append("</hermes_selected_skills>")
    return "\n".join(sections)

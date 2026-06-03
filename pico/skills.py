"""Skill loading, selection, and sticky retention helpers."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


DEFAULT_SKILLS_ROOT = ".pico/skills"
DEFAULT_SKILLS_BUDGET = 1000
DEFAULT_STICKY_RELEASE_MISS_ROUNDS = 2
DEFAULT_MAX_SKILL_LOAD = 2
DEFAULT_DEFAULT_SKILL_LOAD = 1

ALLOWED_KINDS = {"policy", "execution", "analysis"}
ALLOWED_SIDE_EFFECTS = {"none", "external_write"}

CONTINUE_HINTS = {
    "continue",
    "go on",
    "keep going",
    "proceed",
    "继续",
    "接着",
    "继续说",
    "继续做",
}

REQUIRED_DESCRIPTOR_FIELDS = (
    "name",
    "description",
    "use_when",
    "dont_use_when",
    "output",
    "kind",
    "side_effects",
    "related_tools",
)

OPTIONAL_DESCRIPTOR_FIELDS = ("trigger_keywords",)


def _tokenize(text):
    return {token.lower() for token in re.findall(r"[A-Za-z0-9_./:-]+", str(text))}


def _as_string_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]
    result = []
    for item in items:
        text = str(item).strip()
        if text:
            result.append(text)
    return result


def _match_phrase_count(candidates, lower_text, token_set):
    count = 0
    for raw in candidates:
        phrase = str(raw).strip().lower()
        if not phrase:
            continue
        if " " in phrase:
            hit = phrase in lower_text
        else:
            hit = phrase in token_set or phrase in lower_text
        if hit:
            count += 1
    return count


def default_skill_runtime_state():
    return {
        "active_skills": [],
        "miss_rounds_by_skill": {},
        "last_route_source_hash": "",
    }


def normalize_skill_runtime_state(state):
    data = dict(state or {})
    active = []
    for name in _as_string_list(data.get("active_skills", [])):
        if name not in active:
            active.append(name)
    miss_rounds = {}
    for key, value in dict(data.get("miss_rounds_by_skill", {}) or {}).items():
        name = str(key).strip()
        if not name:
            continue
        try:
            miss_rounds[name] = max(0, int(value))
        except Exception:
            continue
    return {
        "active_skills": active,
        "miss_rounds_by_skill": miss_rounds,
        "last_route_source_hash": str(data.get("last_route_source_hash", "")).strip(),
    }


def _descriptor_chars(descriptor):
    parts = [
        descriptor.get("description", ""),
        descriptor.get("output", ""),
        "\n".join(descriptor.get("use_when", [])),
        "\n".join(descriptor.get("dont_use_when", [])),
        "\n".join(descriptor.get("related_tools", [])),
        "\n".join(descriptor.get("trigger_keywords", [])),
    ]
    return sum(len(str(part)) for part in parts)


def _normalize_descriptor(row):
    if not isinstance(row, dict):
        return None
    for field in REQUIRED_DESCRIPTOR_FIELDS:
        if field not in row:
            return None
    name = str(row.get("name", "")).strip()
    description = str(row.get("description", "")).strip()
    output = str(row.get("output", "")).strip()
    if not name or not description or not output:
        return None
    kind = str(row.get("kind", "")).strip().lower()
    if kind not in ALLOWED_KINDS:
        return None
    side_effects = str(row.get("side_effects", "")).strip().lower()
    if side_effects not in ALLOWED_SIDE_EFFECTS:
        return None
    descriptor = {
        "name": name,
        "description": description,
        "use_when": _as_string_list(row.get("use_when", [])),
        "dont_use_when": _as_string_list(row.get("dont_use_when", [])),
        "output": output,
        "kind": kind,
        "side_effects": side_effects,
        "related_tools": [item.lower() for item in _as_string_list(row.get("related_tools", []))],
        "trigger_keywords": _as_string_list(row.get("trigger_keywords", [])),
    }
    return descriptor


def load_skill_library(skills_root):
    root = Path(skills_root)
    index_path = root / "index.json"
    diagnostics = {
        "index_found": index_path.exists(),
        "index_invalid": False,
        "index_missing": not index_path.exists(),
        "index_entry_count": 0,
        "invalid_descriptor_count": 0,
        "missing_skill_file_count": 0,
        "descriptor_chars_total": 0,
    }
    if not index_path.exists():
        return [], diagnostics
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        diagnostics["index_invalid"] = True
        return [], diagnostics
    if isinstance(payload, dict):
        rows = payload.get("skills", [])
    elif isinstance(payload, list):
        rows = payload
    else:
        diagnostics["index_invalid"] = True
        return [], diagnostics
    if not isinstance(rows, list):
        diagnostics["index_invalid"] = True
        return [], diagnostics

    diagnostics["index_entry_count"] = len(rows)
    library = []
    for row in rows:
        descriptor = _normalize_descriptor(row)
        if descriptor is None:
            diagnostics["invalid_descriptor_count"] += 1
            continue
        skill_path = root / descriptor["name"] / "SKILL.md"
        if not skill_path.exists():
            diagnostics["missing_skill_file_count"] += 1
            continue
        descriptor["body"] = skill_path.read_text(encoding="utf-8")
        descriptor["skill_path"] = str(skill_path)
        descriptor["descriptor_chars"] = _descriptor_chars(descriptor)
        diagnostics["descriptor_chars_total"] += descriptor["descriptor_chars"]
        library.append(descriptor)
    return library, diagnostics


def render_available_skills_index(library):
    library = list(library or [])
    if not library:
        return "Available skills:\n- none indexed"
    lines = ["Available skills:"]
    for item in sorted(library, key=lambda row: str(row.get("name", ""))):
        lines.append(
            "  ".join(
                [
                    f"- {item['name']}",
                    f"use_when: {', '.join(item.get('use_when', [])) or '-'}",
                    f"dont_use_when: {', '.join(item.get('dont_use_when', [])) or '-'}",
                    f"output: {item.get('output', '-')}",
                    f"kind: {item.get('kind', '-')}",
                    f"side_effects: {item.get('side_effects', '-')}",
                ]
            )
        )
    return "\n".join(lines)


def render_active_skills_block(active_skills):
    active_skills = list(active_skills or [])
    if not active_skills:
        return ""
    lines = ["Active skill detail:"]
    for item in active_skills:
        lines.append(f"- {item['name']} ({item['kind']}, side_effects={item['side_effects']})")
        lines.append(str(item.get("body", "")).strip())
    return "\n".join(lines).strip()


def active_skills_block_chars(active_skills):
    return len(render_active_skills_block(active_skills))


def parse_skill_selection(payload):
    if not isinstance(payload, dict):
        return None, "selection_schema_invalid"
    if "load_skills" not in payload or "reason" not in payload:
        return None, "selection_schema_invalid"
    names = []
    for name in _as_string_list(payload.get("load_skills", [])):
        if name not in names:
            names.append(name)
    reason = str(payload.get("reason", "")).strip()
    if not reason:
        return None, "selection_schema_invalid"
    return {"load_skills": names, "reason": reason}, ""


def _looks_like_continue_request(user_message):
    text = str(user_message or "").strip().lower()
    if not text:
        return False
    return any(hint in text for hint in CONTINUE_HINTS)


def should_reset_sticky(user_message, task_summary):
    if _looks_like_continue_request(user_message):
        return False
    request_tokens = _tokenize(user_message)
    summary_tokens = _tokenize(task_summary)
    if not request_tokens or not summary_tokens:
        return False
    overlap = len(request_tokens & summary_tokens)
    ratio = overlap / max(1, len(summary_tokens))
    return ratio < 0.15


def _skill_blocked(descriptor, user_message, task_summary):
    lower_text = f"{str(user_message or '').strip()}\n{str(task_summary or '').strip()}".strip().lower()
    token_set = _tokenize(lower_text)
    return _match_phrase_count(descriptor.get("dont_use_when", []), lower_text, token_set) > 0


def _permission_rejected(descriptor, read_only):
    if str(descriptor.get("side_effects", "")).strip().lower() != "external_write":
        return ""
    if read_only:
        return "read_only_external_write"
    return ""


def resolve_skills(
    *,
    library,
    user_message,
    task_summary,
    previous_runtime,
    recent_tool_names,
    proposed_names=None,
    read_only=False,
    skills_budget=DEFAULT_SKILLS_BUDGET,
    sticky_release_miss_rounds=DEFAULT_STICKY_RELEASE_MISS_ROUNDS,
    max_skill_load=DEFAULT_MAX_SKILL_LOAD,
    default_skill_load=DEFAULT_DEFAULT_SKILL_LOAD,
    allow_sticky=True,
):
    library = list(library or [])
    runtime = normalize_skill_runtime_state(previous_runtime)
    recent_tools = {str(name).strip().lower() for name in recent_tool_names if str(name).strip()}
    by_name = {item["name"]: item for item in library}
    selected_names = []
    for name in _as_string_list(proposed_names or []):
        if name not in selected_names:
            selected_names.append(name)

    diagnostics = {
        "skill_scan_count": len(library),
        "skill_proposed_count": len(selected_names),
        "skill_load_count": 0,
        "loaded_skill_names": [],
        "loaded_skill_kinds": [],
        "routing_reject_count": 0,
        "routing_reject_reasons": {},
        "loaded_skill_body_chars": 0,
        "multi_skill_load": False,
        "sticky_kept_count": 0,
        "sticky_released_count": 0,
        "permission_reject_count": 0,
        "permission_reject_reasons": {},
        "skills_detail_budget_reject_count": 0,
        "selection_schema_invalid": False,
        "selection_parse_failed": False,
    }

    def reject(reason, *, permission=False):
        bucket = diagnostics["permission_reject_reasons"] if permission else diagnostics["routing_reject_reasons"]
        bucket[reason] = int(bucket.get(reason, 0)) + 1
        if permission:
            diagnostics["permission_reject_count"] += 1
        diagnostics["routing_reject_count"] += 1

    if len(selected_names) > int(max_skill_load):
        overflow = len(selected_names) - int(max_skill_load)
        selected_names = selected_names[: int(max_skill_load)]
        reject("load_cap_reached")
        if overflow > 1:
            diagnostics["routing_reject_reasons"]["load_cap_reached"] += overflow - 1
            diagnostics["routing_reject_count"] += overflow - 1

    direct = []
    for name in selected_names:
        descriptor = by_name.get(name)
        if descriptor is None:
            reject("unknown_skill")
            continue
        if _skill_blocked(descriptor, user_message, task_summary):
            reject("blocked_by_dont_use_when")
            continue
        permission_reason = _permission_rejected(descriptor, read_only)
        if permission_reason:
            reject(permission_reason, permission=True)
            continue
        direct.append(descriptor)

    if len(direct) > 1:
        kinds = {descriptor["kind"] for descriptor in direct[:2]}
        if kinds != {"policy", "execution"}:
            direct = direct[:1]
            reject("invalid_multi_skill_combo")
    if int(default_skill_load) <= 1 and len(direct) > 1:
        direct = direct[:1]

    loaded = []
    loaded_names = []
    new_miss = {}

    for descriptor in direct:
        loaded.append(descriptor)
        loaded_names.append(descriptor["name"])
        new_miss[descriptor["name"]] = 0

    route_text = f"{str(user_message or '').strip()}\n{str(task_summary or '').strip()}".strip().lower()
    route_hash = hashlib.sha256(route_text.encode("utf-8")).hexdigest() if route_text else ""
    reset_sticky = should_reset_sticky(user_message, task_summary)
    if reset_sticky and runtime["active_skills"] and route_hash and runtime.get("last_route_source_hash") == route_hash:
        reset_sticky = False
    if allow_sticky and not reset_sticky:
        for name in runtime["active_skills"]:
            if name in loaded_names:
                continue
            descriptor = by_name.get(name)
            if descriptor is None:
                diagnostics["sticky_released_count"] += 1
                reject("sticky_missing_descriptor")
                continue
            if _skill_blocked(descriptor, user_message, task_summary):
                diagnostics["sticky_released_count"] += 1
                reject("sticky_blocked_by_dont_use_when")
                continue
            permission_reason = _permission_rejected(descriptor, read_only)
            if permission_reason:
                diagnostics["sticky_released_count"] += 1
                reject(permission_reason, permission=True)
                continue
            miss_prev = int(runtime["miss_rounds_by_skill"].get(name, 0))
            related_tools = set(descriptor.get("related_tools", []))
            related_used = bool(related_tools & recent_tools)
            miss_now = 0 if related_used else miss_prev + 1
            if not related_used and miss_now >= int(sticky_release_miss_rounds):
                diagnostics["sticky_released_count"] += 1
                reject("sticky_released_after_miss")
                continue
            if len(loaded) >= int(max_skill_load):
                diagnostics["sticky_released_count"] += 1
                reject("load_cap_reached")
                continue
            diagnostics["sticky_kept_count"] += 1
            loaded.append(descriptor)
            loaded_names.append(name)
            new_miss[name] = miss_now
    elif reset_sticky and runtime["active_skills"]:
        diagnostics["sticky_released_count"] += len(runtime["active_skills"])
        reject("goal_shift_reset")

    total_body_chars = sum(len(str(item.get("body", ""))) for item in loaded)
    total_block_chars = active_skills_block_chars(loaded)
    if total_block_chars > int(skills_budget):
        diagnostics["skills_detail_budget_reject_count"] = 1
        reject("skills_budget_exceeded")
        loaded = []
        loaded_names = []
        new_miss = {}

    diagnostics["skill_load_count"] = len(loaded)
    diagnostics["loaded_skill_names"] = list(loaded_names)
    diagnostics["loaded_skill_kinds"] = [item["kind"] for item in loaded]
    diagnostics["loaded_skill_body_chars"] = total_body_chars if loaded else 0
    diagnostics["multi_skill_load"] = len(loaded) > 1

    next_runtime = {
        "active_skills": loaded_names,
        "miss_rounds_by_skill": {name: int(new_miss.get(name, 0)) for name in loaded_names if int(new_miss.get(name, 0)) > 0},
        "last_route_source_hash": route_hash,
    }
    return {
        "loaded_skills": loaded,
        "skill_runtime": next_runtime,
        "diagnostics": diagnostics,
    }

"""Prompt 组装与上下文预算控制。

这个模块负责决定：每一轮到底把多少 prefix、memory、相关笔记、历史
以及当前用户请求送进模型。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass


DEFAULT_TOTAL_BUDGET = 13000
DEFAULT_SECTION_BUDGETS = {
    "prefix": 3600,
    "skills": 1000,
    "memory": 1600,
    "relevant_memory": 1200,
    "history": 5200,
}
DEFAULT_SECTION_FLOORS = {
    "prefix": 1200,
    "skills": 1000,
    "memory": 400,
    "relevant_memory": 300,
    "history": 1500,
}
DEFAULT_REDUCTION_ORDER = ("relevant_memory", "history", "memory", "prefix")
SECTION_ORDER = ("prefix", "skills", "memory", "relevant_memory", "history", "current_request")
CURRENT_REQUEST_SECTION = "current_request"
RELEVANT_MEMORY_LIMIT = 3


def _tail_clip(text, limit):
    text = str(text)
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


@dataclass
class SectionRender:
    raw: str
    budget: int
    rendered: str
    details: dict | None = None

    @property
    def raw_chars(self):
        return len(self.raw)

    @property
    def rendered_chars(self):
        return len(self.rendered)


class ContextManager:
    def __init__(
        self,
        agent,
        total_budget=DEFAULT_TOTAL_BUDGET,
        section_budgets=None,
        section_floors=None,
        reduction_order=None,
    ):
        self.agent = agent
        self.total_budget = int(total_budget)
        self.section_budgets = dict(DEFAULT_SECTION_BUDGETS)
        if section_budgets:
            self.section_budgets.update({str(key): int(value) for key, value in section_budgets.items()})
        self._section_floor_overrides = {str(key): int(value) for key, value in (section_floors or {}).items()}
        self.section_floors = self._compute_section_floors()
        self.reduction_order = tuple(reduction_order or DEFAULT_REDUCTION_ORDER)

    def build(self, user_message):
        """按预算组装一轮完整 prompt。

        为什么存在：
        仅靠用户这一轮输入，模型并不知道当前仓库状态、会话里已经读过什么、
        哪些旧信息还值得继续参考。这个函数负责把“稳定基线 + 工作记忆 +
        相关笔记 + 历史 + 当前请求”拼成真正发给模型的 prompt。

        输入 / 输出：
        - 输入：`user_message`，也就是用户当前这一轮的新请求。
        - 输出：`(prompt, metadata)`。
          `prompt` 是最终发送给模型的文本；
          `metadata` 记录了每个 section 的原始长度、裁剪后的长度、是否触发了
          预算收缩等信息，后续会进入 trace/report，便于解释这轮 prompt
          是怎么被拼出来的。

        在 agent 链路里的位置：
        它位于 `Pico.ask()` 的每轮模型调用之前，是“真正发请求给模型”
        的最后一道组装工序。`WorkspaceContext` 提供稳定前缀，`LayeredMemory`
        提供工作记忆，这个函数则把它们和当前请求合成一份可控大小的 prompt。
        """
        user_message = str(user_message)
        self.section_floors = self._compute_section_floors()
        memory_enabled = True
        relevant_memory_enabled = True
        context_reduction_enabled = True
        if hasattr(self.agent, "feature_enabled"):
            memory_enabled = self.agent.feature_enabled("memory")
            relevant_memory_enabled = self.agent.feature_enabled("relevant_memory")
            context_reduction_enabled = self.agent.feature_enabled("context_reduction")
        section_texts = {
            "prefix": str(getattr(self.agent, "prefix", "")),
            "skills": (
                str(self.agent.skills_section_text())
                if hasattr(self.agent, "skills_section_text")
                else "Available skills:\n- none indexed"
            ),
            "memory": (
                "Memory:\n- disabled"
                if not memory_enabled
                else str(
                    self.agent.memory_text_core()
                    if hasattr(self.agent, "memory_text_core")
                    else self.agent.memory_text()
                )
            ),
            "history": "",
            CURRENT_REQUEST_SECTION: f"Current user request:\n{user_message}",
        }
        checkpoint_text = ""
        if hasattr(self.agent, "render_checkpoint_text"):
            checkpoint_text = str(self.agent.render_checkpoint_text() or "").strip()
        if checkpoint_text:
            section_texts["prefix"] = section_texts["prefix"] + "\n\n" + checkpoint_text
        selected_notes = []
        if memory_enabled and relevant_memory_enabled and hasattr(self.agent, "memory") and hasattr(self.agent.memory, "retrieval_candidates"):
            selected_notes = self.agent.memory.retrieval_candidates(user_message, limit=RELEVANT_MEMORY_LIMIT)

        if not context_reduction_enabled:
            rendered = self._render_sections_without_reduction(section_texts, selected_notes=selected_notes)
            prompt = self._assemble_prompt(rendered)
            metadata = self._metadata(
                prompt=prompt,
                rendered=rendered,
                budgets={section: render.budget for section, render in rendered.items() if section != CURRENT_REQUEST_SECTION},
                reduction_log=[],
                selected_notes=selected_notes,
                user_message=user_message,
                section_texts=section_texts,
            )
            return prompt, metadata

        budgets = dict(self.section_budgets)
        rendered = self._render_sections(section_texts, budgets, selected_notes=selected_notes)
        prompt = self._assemble_prompt(rendered)
        reduction_log = []

        while len(prompt) > self.total_budget:
            overflow = len(prompt) - self.total_budget
            reduced = False
            for section in self.reduction_order:
                floor = int(self.section_floors.get(section, 0))
                current_budget = int(budgets.get(section, 0))
                if current_budget <= floor:
                    continue
                new_budget = max(floor, current_budget - overflow)
                if new_budget >= current_budget:
                    continue
                reduction_log.append(
                    {
                        "section": section,
                        "before_chars": current_budget,
                        "after_chars": new_budget,
                        "overflow_chars": overflow,
                    }
                )
                budgets[section] = new_budget
                rendered = self._render_sections(section_texts, budgets, selected_notes=selected_notes)
                prompt = self._assemble_prompt(rendered)
                reduced = True
                break
            if not reduced:
                break

        metadata = self._metadata(
            prompt=prompt,
            rendered=rendered,
            budgets=budgets,
            reduction_log=reduction_log,
            selected_notes=selected_notes,
            user_message=user_message,
            section_texts=section_texts,
        )
        return prompt, metadata

    def _render_sections_without_reduction(self, section_texts, selected_notes=None):
        selected_notes = selected_notes or []
        relevant_lines = ["Relevant memory:"]
        if selected_notes:
            relevant_lines.extend(f"- {note['text']}" for note in selected_notes)
        else:
            relevant_lines.append("- none")
        relevant_raw = "\n".join(relevant_lines)
        history = list(getattr(self.agent, "session", {}).get("history", []))
        history_raw = self._raw_history_text(history)
        skills_render = self._render_skills_section(section_texts["skills"], budget=None)
        return {
            "prefix": SectionRender(raw=section_texts["prefix"], budget=len(section_texts["prefix"]), rendered=section_texts["prefix"], details={}),
            "skills": SectionRender(
                raw=skills_render.raw,
                budget=len(skills_render.raw),
                rendered=skills_render.rendered,
                details=dict(skills_render.details or {}),
            ),
            "memory": SectionRender(raw=section_texts["memory"], budget=len(section_texts["memory"]), rendered=section_texts["memory"], details={}),
            "relevant_memory": SectionRender(
                raw=relevant_raw,
                budget=len(relevant_raw),
                rendered=relevant_raw,
                details={
                    "selected_notes": [note["text"] for note in selected_notes],
                    "rendered_notes": [note["text"] for note in selected_notes],
                    "selected_count": len(selected_notes),
                    "rendered_count": len(selected_notes),
                    "note_budget": 0,
                },
            ),
            "history": SectionRender(raw=history_raw, budget=len(history_raw), rendered=history_raw, details={"rendered_entries": []}),
            CURRENT_REQUEST_SECTION: SectionRender(
                raw=section_texts[CURRENT_REQUEST_SECTION],
                budget=0,
                rendered=section_texts[CURRENT_REQUEST_SECTION],
                details={},
            ),
        }

    def _compute_section_floors(self):
        floors = {
            section: max(20, int(budget) // 4)
            for section, budget in self.section_budgets.items()
        }
        floors.update(self._section_floor_overrides)
        return floors

    def _render_sections(self, section_texts, budgets, selected_notes=None):
        rendered = {}
        for section in SECTION_ORDER:
            budget = budgets.get(section)
            if section == CURRENT_REQUEST_SECTION:
                raw = section_texts[section]
                rendered[section] = SectionRender(raw=raw, budget=0, rendered=raw, details={})
            elif section == "skills":
                rendered[section] = self._render_skills_section(section_texts[section], int(budget or 0))
            elif section == "relevant_memory":
                rendered[section] = self._render_relevant_memory_v2(selected_notes or [], int(budget or 0))
            elif section == "history":
                rendered[section] = self._render_history_section(int(budget or 0))
            else:
                raw = section_texts[section]
                rendered_text = _tail_clip(raw, int(budget)) if budget is not None else raw
                rendered[section] = SectionRender(raw=raw, budget=int(budget) if budget is not None else 0, rendered=rendered_text, details={})
        return rendered

    def _render_skills_section(self, skills_text, budget):
        raw = str(skills_text or "").strip()
        payload = self.agent.skills_section_payload() if hasattr(self.agent, "skills_section_payload") else {}
        if budget is None:
            budget = len(raw)
        return SectionRender(
            raw=raw,
            budget=int(budget),
            rendered=raw,
            details={
                "active_skill_names": [
                    str(name).strip()
                    for name in list((payload or {}).get("names", []) or [])
                    if str(name).strip()
                ],
                "available_skills_chars": len(str((payload or {}).get("available_block", "") or "")),
                "active_skill_chars": len(str((payload or {}).get("active_block", "") or "")),
                "skills_budget_chars": int((payload or {}).get("budget_chars", 0) or 0),
            },
        )

    def _render_relevant_memory(self, selected_notes, budget):
        header = "Relevant memory:"
        note_texts = [str(note.get("text", "")) for note in selected_notes if str(note.get("text", "")).strip()]
        raw_lines = [header] + [f"- {text}" for text in note_texts]
        raw = "\n".join(raw_lines) if note_texts else "\n".join([header, "- none"])
        if not note_texts:
            rendered = raw
            return SectionRender(
                raw=raw,
                budget=budget,
                rendered=rendered,
                details={
                    "selected_notes": [],
                    "rendered_notes": [],
                    "selected_count": 0,
                    "rendered_count": 0,
                    "note_budget": 0,
                },
            )

        per_note_budget = self._per_note_budget(budget, len(note_texts), header)
        rendered_notes = []
        while True:
            # 璁╂瘡鏉?note 骞冲垎杩欎竴娈电殑棰勭畻锛岄伩鍏嶄竴鏉¤秴闀跨瑪璁版妸鍏朵粬绗旇閮芥尋鎺夈€?            rendered_notes = [_tail_clip(text, per_note_budget) for text in note_texts]
            rendered = "\n".join([header] + [f"- {text}" for text in rendered_notes])
            if len(rendered) <= budget or per_note_budget <= 1:
                break
            per_note_budget -= 1

        if len(rendered) > budget and budget > 0:
            rendered = _tail_clip(raw, budget)
            rendered_notes = [rendered]

        return SectionRender(
            raw=raw,
            budget=budget,
            rendered=rendered,
            details={
                "selected_notes": note_texts,
                "rendered_notes": rendered_notes,
                "selected_count": len(note_texts),
                "rendered_count": len(rendered_notes),
                "note_budget": per_note_budget,
            },
        )

    def _per_note_budget(self, budget, note_count, header):
        if note_count <= 0:
            return 0
        overhead = len(header) + 3 * note_count
        usable = max(0, budget - overhead)
        return max(1, usable // note_count)

    def _render_relevant_memory_v2(self, selected_notes, budget):
        header = "Relevant memory:"
        note_rows = []
        for note in selected_notes:
            text = str(note.get("text", "")).strip()
            if not text:
                continue
            note_rows.append(
                {
                    "text": text,
                    "decision_locked": self._is_decision_locked_note(note),
                }
            )
        note_texts = [row["text"] for row in note_rows]
        raw_lines = [header] + [f"- {text}" for text in note_texts]
        raw = "\n".join(raw_lines) if note_texts else "\n".join([header, "- none"])
        if not note_texts:
            return SectionRender(
                raw=raw,
                budget=budget,
                rendered=raw,
                details={
                    "selected_notes": [],
                    "rendered_notes": [],
                    "selected_count": 0,
                    "rendered_count": 0,
                    "note_budget": 0,
                    "decision_lock_preserved_count": 0,
                },
            )

        locked_texts = [row["text"] for row in note_rows if row["decision_locked"]]
        unlocked_texts = [row["text"] for row in note_rows if not row["decision_locked"]]
        rendered_notes = []
        decision_lock_preserved_count = 0
        used_locked_chars = 0
        for text in locked_texts:
            extra = len(text) + 3
            if budget <= 0:
                break
            if len(header) + used_locked_chars + extra <= budget:
                rendered_notes.append(text)
                used_locked_chars += extra
                decision_lock_preserved_count += 1

        remaining_budget = max(0, budget - used_locked_chars)
        per_note_budget = self._per_note_budget(remaining_budget, len(unlocked_texts), header)
        unlocked_rendered = []
        if unlocked_texts:
            while True:
                unlocked_rendered = [_tail_clip(text, per_note_budget) for text in unlocked_texts]
                candidate_notes = rendered_notes + unlocked_rendered
                candidate_rendered = "\n".join([header] + [f"- {text}" for text in candidate_notes])
                if len(candidate_rendered) <= budget or per_note_budget <= 1:
                    rendered_notes = candidate_notes
                    break
                per_note_budget -= 1

        rendered = "\n".join([header] + [f"- {text}" for text in rendered_notes]) if rendered_notes else "\n".join([header, "- none"])
        if len(rendered) > budget and budget > 0:
            rendered = _tail_clip(raw, budget)
            rendered_notes = [rendered]
            decision_lock_preserved_count = 0
            per_note_budget = self._per_note_budget(budget, len(note_texts), header)

        return SectionRender(
            raw=raw,
            budget=budget,
            rendered=rendered,
            details={
                "selected_notes": note_texts,
                "rendered_notes": rendered_notes,
                "selected_count": len(note_texts),
                "rendered_count": len(rendered_notes),
                "note_budget": per_note_budget,
                "decision_lock_preserved_count": decision_lock_preserved_count,
            },
        )

    def _render_history_section(self, budget):
        history = list(getattr(self.agent, "session", {}).get("history", []))
        raw = self._raw_history_text(history)
        diagnostics = {
            "compacted_tool_results_count": 0,
            "compacted_history_segments_count": 0,
            "dropped_history_entries_count": 0,
            "preserved_critical_events_count": 0,
            "identifier_guard_fallback_count": 0,
            "decision_lock_preserved_count": 0,
            "dropped_history_by_grade": {},
            "dropped_history_by_role": {},
            "reduced_history_by_grade": {},
            "reduced_history_by_role": {},
        }
        if not history:
            rendered = "Transcript:\n- empty"
            return SectionRender(
                raw=raw,
                budget=budget,
                rendered=rendered,
                details={
                    "rendered_entries": [],
                    "older_entries_count": 0,
                    "collapsed_duplicate_reads": 0,
                    "reused_file_summary_count": 0,
                    "summarized_tool_count": 0,
                    **diagnostics,
                },
            )

        recent_window = 6
        recent_start = max(0, len(history) - recent_window)
        history_entries, history_details = self._compressed_history_entries(history, recent_start)
        compaction_state_changed = False
        for entry in history_entries:
            compaction_state_changed = self._mark_tool_compacted(entry, False) or compaction_state_changed
        preserved_critical_count = 0
        rendered_entries = []
        for entry in reversed(history_entries):
            recent = bool(entry.get("recent", False))
            grade = self._normalize_grade(entry.get("grade", "normal"))
            candidate_lines = list(entry.get("lines", []))
            candidate_entries = candidate_lines + rendered_entries
            candidate_rendered = "\n".join(["Transcript:", *candidate_entries])
            if len(candidate_rendered) <= budget:
                rendered_entries = candidate_entries
                if grade == "critical":
                    preserved_critical_count += 1
                continue
            if grade == "noise" and not recent:
                diagnostics["dropped_history_entries_count"] += 1
                self._bump_counter(diagnostics["dropped_history_by_grade"], grade)
                self._bump_counter(diagnostics["dropped_history_by_role"], str(entry.get("role", "unknown")))
                continue
            if entry.get("role") == "tool" and entry.get("compact_line"):
                guard = self._identifier_guard_ok(entry.get("raw_content", ""), entry["compact_line"])
                if guard:
                    compact_lines = [entry["compact_line"]]
                    compact_entries = compact_lines + rendered_entries
                    compact_rendered = "\n".join(["Transcript:", *compact_entries])
                    if len(compact_rendered) <= budget:
                        compaction_state_changed = self._mark_tool_compacted(entry, True) or compaction_state_changed
                        diagnostics["compacted_tool_results_count"] += 1
                        diagnostics["compacted_history_segments_count"] += 1
                        self._bump_counter(diagnostics["reduced_history_by_grade"], grade)
                        self._bump_counter(diagnostics["reduced_history_by_role"], str(entry.get("role", "unknown")))
                        rendered_entries = compact_entries
                        if grade == "critical":
                            preserved_critical_count += 1
                        continue
                else:
                    diagnostics["identifier_guard_fallback_count"] += 1
            available = budget - len("Transcript:")
            if rendered_entries:
                available -= sum(len(line) + 1 for line in rendered_entries)
            min_chars = 20
            if grade == "critical":
                min_chars = 60
            elif grade == "important":
                min_chars = 45
            elif recent:
                min_chars = 30
            available = max(min_chars, available - 1)
            clipped_lines = [_tail_clip(line, available) for line in candidate_lines]
            clipped_entries = clipped_lines + rendered_entries
            clipped_rendered = "\n".join(["Transcript:", *clipped_entries])
            if len(clipped_rendered) <= budget:
                rendered_entries = clipped_entries
                diagnostics["compacted_history_segments_count"] += 1
                self._bump_counter(diagnostics["reduced_history_by_grade"], grade)
                self._bump_counter(diagnostics["reduced_history_by_role"], str(entry.get("role", "unknown")))
                if grade == "critical":
                    preserved_critical_count += 1
                continue
            diagnostics["dropped_history_entries_count"] += 1
            self._bump_counter(diagnostics["dropped_history_by_grade"], grade)
            self._bump_counter(diagnostics["dropped_history_by_role"], str(entry.get("role", "unknown")))
        diagnostics["preserved_critical_events_count"] = preserved_critical_count
        rendered = "\n".join(["Transcript:", *rendered_entries])

        if len(rendered) > budget and budget > 0:
            rendered = _tail_clip(raw, budget)
        if compaction_state_changed and hasattr(self.agent, "session_store"):
            self.agent.session_store.save(self.agent.session)

        return SectionRender(
            raw=raw,
            budget=budget,
            rendered=rendered,
            details={
                "recent_window": recent_window,
                "recent_start": recent_start,
                "rendered_entries": rendered_entries,
                **history_details,
                **diagnostics,
            },
        )

    def _compressed_history_entries(self, history, recent_start):
        entries = []
        seen_older_reads = set()
        details = {
            "older_entries_count": 0,
            "collapsed_duplicate_reads": 0,
            "reused_file_summary_count": 0,
            "summarized_tool_count": 0,
        }

        for index, item in enumerate(history):
            recent = index >= recent_start
            grade = self._normalize_grade(item.get("grade", "normal"))
            grade_reason = str(item.get("grade_reason", "regular_history")).strip() or "regular_history"
            if recent:
                line_limit = 900
                entries.append(
                    {
                        "recent": True,
                        "history_index": index,
                        "history_item": item,
                        "role": item.get("role"),
                        "grade": grade,
                        "grade_reason": grade_reason,
                        "raw_content": str(item.get("content", "")),
                        "compact_line": self._tool_compact_line(item) if item.get("role") == "tool" else "",
                        "lines": self._render_history_item(item, line_limit),
                    }
                )
                continue

            if item["role"] == "tool" and item["name"] == "read_file":
                path = str(item["args"].get("path", "")).strip()
                if path in seen_older_reads:
                    details["collapsed_duplicate_reads"] += 1
                    continue
                seen_older_reads.add(path)
                summary = self._reusable_file_summary(path)
                if summary:
                    entries.append(
                        {
                            "recent": False,
                            "history_index": index,
                            "history_item": item,
                            "role": item.get("role"),
                            "grade": grade,
                            "grade_reason": grade_reason,
                            "raw_content": str(item.get("content", "")),
                            "compact_line": self._tool_compact_line(item),
                            "lines": [f"{path} -> {summary}"],
                        }
                    )
                    details["older_entries_count"] += 1
                    details["reused_file_summary_count"] += 1
                    continue

            if item["role"] == "tool":
                summary_line = self._summarize_old_tool_item(item)
                entries.append(
                    {
                        "recent": False,
                        "history_index": index,
                        "history_item": item,
                        "role": item.get("role"),
                        "grade": grade,
                        "grade_reason": grade_reason,
                        "raw_content": str(item.get("content", "")),
                        "compact_line": self._tool_compact_line(item),
                        "lines": [summary_line],
                    }
                )
                details["older_entries_count"] += 1
                details["summarized_tool_count"] += 1
                continue

            entries.append(
                {
                    "recent": False,
                    "history_index": index,
                    "history_item": item,
                    "role": item.get("role"),
                    "grade": grade,
                    "grade_reason": grade_reason,
                    "raw_content": str(item.get("content", "")),
                    "compact_line": self._tool_compact_line(item) if item.get("role") == "tool" else "",
                    "lines": self._render_history_item(item, 60),
                }
            )

        return entries, details

    def _reusable_file_summary(self, path):
        memory = getattr(self.agent, "memory", None)
        if memory is None or not hasattr(memory, "to_dict"):
            return ""
        snapshot = memory.to_dict()
        summary = snapshot.get("file_summaries", {}).get(str(path), {})
        if not summary:
            return ""
        return str(summary.get("summary", "")).strip()

    def _summarize_old_tool_item(self, item):
        if item["name"] == "run_shell":
            command = str(item["args"].get("command", "")).strip() or "shell"
            lines = [line.strip() for line in str(item.get("content", "")).splitlines() if line.strip()]
            summary = " | ".join(lines[:3]) if lines else "(empty)"
            return f"{command} -> {summary}"
        return self._render_history_item(item, 60)[0]

    def _raw_history_text(self, history):
        if not history:
            return "Transcript:\n- empty"
        lines = []
        for item in history:
            if item["role"] == "tool":
                lines.append(f"[tool:{item['name']}] {json.dumps(item['args'], sort_keys=True)}")
                lines.append(str(item["content"]))
            else:
                lines.append(f"[{item['role']}] {item['content']}")
        return "\n".join(["Transcript:", *lines])

    def _render_history_item(self, item, line_limit):
        if item["role"] == "tool":
            prefix = f"[tool:{item['name']}] {json.dumps(item['args'], sort_keys=True)}"
            content = _tail_clip(item["content"], max(20, line_limit))
            return [prefix, content]
        return [f"[{item['role']}] {_tail_clip(item['content'], line_limit)}"]

    def _tool_compact_line(self, item):
        if item.get("role") != "tool":
            return ""
        compact = str(item.get("compact_content", "")).strip()
        if compact:
            return compact
        return self._render_history_item(item, 80)[-1]

    @staticmethod
    def _normalize_grade(value):
        grade = str(value or "normal").strip().lower()
        if grade in {"critical", "important", "normal", "noise"}:
            return grade
        return "normal"

    @staticmethod
    def _grade_weight(grade):
        weights = {
            "critical": 3,
            "important": 2,
            "normal": 1,
            "noise": 0,
        }
        return weights.get(str(grade), 1)

    @staticmethod
    def _bump_counter(bucket, key):
        label = str(key or "unknown")
        bucket[label] = int(bucket.get(label, 0)) + 1

    def _reduction_hits_by_section(self, reduction_log):
        hits = {section: 0 for section in SECTION_ORDER if section != CURRENT_REQUEST_SECTION}
        for row in reduction_log:
            section = str(row.get("section", "")).strip()
            if section in hits:
                hits[section] += 1
        return hits

    def _dominant_reduction_section(self, reduction_log):
        hits = self._reduction_hits_by_section(reduction_log)
        if not any(hits.values()):
            return ""
        return max(sorted(hits), key=lambda section: hits[section])

    @staticmethod
    def _dominant_counter_key(counter):
        data = dict(counter or {})
        if not data:
            return ""
        return max(sorted(data), key=lambda key: int(data[key]))

    def _mark_tool_compacted(self, entry, compacted):
        item = entry.get("history_item")
        if not isinstance(item, dict):
            return False
        if item.get("role") != "tool":
            return False
        current = bool(item.get("is_compacted", False))
        if current == bool(compacted):
            return False
        item["is_compacted"] = bool(compacted)
        return True

    def _is_decision_locked_note(self, note):
        tags = {str(tag).strip().lower() for tag in note.get("tags", [])}
        source = str(note.get("source", "")).strip().lower()
        text = str(note.get("text", "")).strip()
        if "decision" in tags or "key-decisions" in tags:
            return True
        if source == "key-decisions":
            return True
        if source.startswith("task_compact") and "Architecture decisions" in text:
            return True
        return False

    def _identifier_guard_ok(self, raw_text, compact_text):
        raw_set = self._workspace_identifiers(raw_text)
        if not raw_set:
            return True
        compact_set = self._workspace_identifiers(compact_text)
        return raw_set.issubset(compact_set)

    def _workspace_identifiers(self, text):
        raw = str(text or "")
        tokens = set()
        for token in re.findall(r"[A-Za-z0-9_./:-]+", raw):
            if "/" in token or "\\" in token:
                normalized = token.replace("\\", "/").strip()
                if normalized and ".." not in normalized and len(normalized) > 2:
                    tokens.add(normalized)
                    continue
            if re.fullmatch(r"(run|task|checkpoint)_[A-Za-z0-9-]+", token):
                tokens.add(token)
            if re.fullmatch(r"[0-9a-f]{7,40}", token):
                tokens.add(token)
            if re.fullmatch(r"https?://[^\\s]+", token):
                tokens.add(token)
            if re.fullmatch(r"[A-Za-z0-9._-]+:[0-9]{2,5}", token):
                tokens.add(token)
        root = str(getattr(self.agent, "root", "") or "")
        if not root:
            return tokens
        scoped = set()
        for token in tokens:
            if token.startswith(root.replace("\\", "/")) or os.path.basename(token) in token:
                scoped.add(token)
        return scoped

    def _assemble_prompt(self, rendered):
        return "\n\n".join(
            [
                rendered["prefix"].rendered,
                rendered["skills"].rendered,
                rendered["memory"].rendered,
                rendered["relevant_memory"].rendered,
                rendered["history"].rendered,
                rendered[CURRENT_REQUEST_SECTION].rendered,
            ]
        ).strip()

    def _metadata(self, prompt, rendered, budgets, reduction_log, selected_notes, user_message, section_texts):
        section_metadata = {}
        for section in SECTION_ORDER[:-1]:
            section_metadata[section] = {
                "raw_chars": rendered[section].raw_chars,
                "budget_chars": int(budgets.get(section, 0)),
                "rendered_chars": rendered[section].rendered_chars,
            }
        section_metadata[CURRENT_REQUEST_SECTION] = {
            "raw_chars": len(section_texts[CURRENT_REQUEST_SECTION]),
            "budget_chars": None,
            "rendered_chars": len(rendered[CURRENT_REQUEST_SECTION].rendered),
        }
        runtime_skills_diag = {}
        if hasattr(self.agent, "skills_diagnostics"):
            runtime_skills_diag = dict(self.agent.skills_diagnostics() or {})
        skills_details = dict(rendered["skills"].details or {})
        runtime_skills_diag.update(
            {
                "injected_skill_chars": int(skills_details.get("active_skill_chars", len(str(getattr(self.agent, "active_skills_block", "") or "")))),
                "active_skill_names": list(skills_details.get("active_skill_names", runtime_skills_diag.get("loaded_skill_names", [])) or []),
                "skills_index_chars": int(skills_details.get("available_skills_chars", runtime_skills_diag.get("skills_index_chars", 0) or 0)),
                "skills_detail_chars": int(skills_details.get("active_skill_chars", runtime_skills_diag.get("skills_detail_chars", 0) or 0)),
                "skills_budget_chars": int(skills_details.get("skills_budget_chars", runtime_skills_diag.get("skills_budget_chars", 0) or 0)),
            }
        )
        return {
            "prompt_chars": len(prompt),
            "prompt_budget_chars": self.total_budget,
            "prompt_over_budget": len(prompt) > self.total_budget,
            "section_order": list(SECTION_ORDER),
            "section_budgets": {
                section: (None if section == CURRENT_REQUEST_SECTION else int(budgets.get(section, 0)))
                for section in SECTION_ORDER
            },
            "sections": section_metadata,
            "budget_reductions": reduction_log,
            "reduction_order": list(self.reduction_order),
            "relevant_memory": {
                "limit": RELEVANT_MEMORY_LIMIT,
                "selected_count": len(selected_notes),
                "selected_notes": [note["text"] for note in selected_notes],
                "selected_sources": [str(note.get("source", "")).strip() for note in selected_notes],
                "selected_kinds": [str(note.get("kind", "episodic")).strip() or "episodic" for note in selected_notes],
                "selected_durable_count": sum(
                    1 for note in selected_notes if (str(note.get("kind", "episodic")).strip() or "episodic") == "durable"
                ),
                "raw_chars": rendered["relevant_memory"].raw_chars,
                "rendered_chars": rendered["relevant_memory"].rendered_chars,
                "rendered_notes": list(rendered["relevant_memory"].details.get("rendered_notes", [])),
                "rendered_count": int(rendered["relevant_memory"].details.get("rendered_count", 0)),
            },
            "history": {
                "raw_chars": rendered["history"].raw_chars,
                "rendered_chars": rendered["history"].rendered_chars,
                "older_entries_count": int(rendered["history"].details.get("older_entries_count", 0)),
                "collapsed_duplicate_reads": int(rendered["history"].details.get("collapsed_duplicate_reads", 0)),
                "reused_file_summary_count": int(rendered["history"].details.get("reused_file_summary_count", 0)),
                "summarized_tool_count": int(rendered["history"].details.get("summarized_tool_count", 0)),
            },
            "context_diagnostics": {
                "largest_section": max(SECTION_ORDER, key=lambda section: rendered[section].raw_chars),
                "largest_section_chars": max(rendered[section].raw_chars for section in SECTION_ORDER),
                "reduction_hits_by_section": self._reduction_hits_by_section(reduction_log),
                "dominant_reduction_section": self._dominant_reduction_section(reduction_log),
                "most_reduced_section": (
                    max(reduction_log, key=lambda row: row["before_chars"] - row["after_chars"])["section"]
                    if reduction_log
                    else ""
                ),
                "most_reduced_chars": (
                    max((row["before_chars"] - row["after_chars"]) for row in reduction_log)
                    if reduction_log
                    else 0
                ),
                "compacted_tool_results_count": int(rendered["history"].details.get("compacted_tool_results_count", 0)),
                "compacted_history_segments_count": int(rendered["history"].details.get("compacted_history_segments_count", 0)),
                "dropped_history_entries_count": int(rendered["history"].details.get("dropped_history_entries_count", 0)),
                "dropped_history_by_grade": dict(rendered["history"].details.get("dropped_history_by_grade", {}) or {}),
                "dropped_history_by_role": dict(rendered["history"].details.get("dropped_history_by_role", {}) or {}),
                "reduced_history_by_grade": dict(rendered["history"].details.get("reduced_history_by_grade", {}) or {}),
                "reduced_history_by_role": dict(rendered["history"].details.get("reduced_history_by_role", {}) or {}),
                "dominant_dropped_grade": self._dominant_counter_key(rendered["history"].details.get("dropped_history_by_grade", {})),
                "dominant_dropped_role": self._dominant_counter_key(rendered["history"].details.get("dropped_history_by_role", {})),
                "preserved_critical_events_count": int(rendered["history"].details.get("preserved_critical_events_count", 0)),
                "identifier_guard_fallback_count": int(rendered["history"].details.get("identifier_guard_fallback_count", 0)),
                "decision_lock_preserved_count": int(rendered["history"].details.get("decision_lock_preserved_count", 0))
                + int(rendered["relevant_memory"].details.get("decision_lock_preserved_count", 0)),
                "current_request_preserved": True,
                "pressure_ratio": (float(len(prompt)) / float(self.total_budget)) if self.total_budget > 0 else 0.0,
            },
            "skills_diagnostics": runtime_skills_diag,
            "current_request": {
                "text": user_message,
                "raw_chars": len(user_message),
                "rendered_chars": len(user_message),
                "section_chars": len(rendered[CURRENT_REQUEST_SECTION].rendered),
            },
        }

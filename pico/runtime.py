"""Agent 运行时核心逻辑。

Pico 就是包在模型外面的控制循环：负责组 prompt、解析模型输出、
校验并执行工具、写 trace、更新工作记忆，以及在合适的时候停下来。
"""

import json
import os
import re
import textwrap
import uuid
import hashlib
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import memory as memorylib
from . import skills as skillslib
from .context_manager import ContextManager
from .run_store import RunStore
from .sandbox import (
    SANDBOX_ACTION_ASK,
    SANDBOX_ACTION_DENY,
    SandboxConfig,
    evaluate_shell,
    normalize_config,
)
from .task_state import TaskState
from . import tools as toolkit
from .workspace import IGNORED_PATH_NAMES, MAX_HISTORY, WorkspaceContext, clip, now

SENSITIVE_ENV_NAME_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD")
REDACTED_VALUE = "<redacted>"
DEFAULT_SHELL_ENV_ALLOWLIST = ("HOME", "LANG", "LC_ALL", "LC_CTYPE", "LOGNAME", "PATH", "PWD", "SHELL", "TERM", "TMPDIR", "TMP", "TEMP", "USER")
DEFAULT_FEATURE_FLAGS = {
    "memory": True,
    "relevant_memory": True,
    "context_reduction": True,
    "prompt_cache": True,
    "skills": True,
}
CHECKPOINT_SCHEMA_VERSION = "phase1-v1"
CHECKPOINT_NONE_STATUS = "no-checkpoint"
CHECKPOINT_FULL_VALID_STATUS = "full-valid"
CHECKPOINT_PARTIAL_STALE_STATUS = "partial-stale"
CHECKPOINT_WORKSPACE_MISMATCH_STATUS = "workspace-mismatch"
CHECKPOINT_SCHEMA_MISMATCH_STATUS = "schema-mismatch"
DURABLE_MEMORY_INTENT_PATTERN = re.compile(r"(?i)\b(capture|remember|save|store|persist|note)\b")
DURABLE_MEMORY_INTENT_ZH_PATTERN = re.compile(r"(记住|保存|记录|沉淀|长期记忆|持久记忆)")
DURABLE_MEMORY_LINE_PATTERNS = (
    ("project-conventions", re.compile(r"(?i)^Project convention:\s*(.+)$")),
    ("key-decisions", re.compile(r"(?i)^Decision:\s*(.+)$")),
    ("dependency-facts", re.compile(r"(?i)^Dependency:\s*(.+)$")),
    ("user-preferences", re.compile(r"(?i)^Preference:\s*(.+)$")),
    ("project-conventions", re.compile(r"^项目约定：\s*(.+)$")),
    ("key-decisions", re.compile(r"^决策：\s*(.+)$")),
    ("dependency-facts", re.compile(r"^依赖：\s*(.+)$")),
    ("user-preferences", re.compile(r"^偏好：\s*(.+)$")),
)
SECRET_SHAPED_TEXT_PATTERN = re.compile(r"(?i)(\b(api[_ -]?key|token|secret|password)\b|sk-[A-Za-z0-9_-]{6,})")


@dataclass
class PromptPrefix:
    # prefix 除了文本本身，还带一小份元数据，
    # 这样 runtime 才能明确判断 prefix 是否可以复用。
    text: str
    hash: str
    workspace_fingerprint: str
    tool_signature: str
    built_at: str


class SessionStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, session_id):
        return self.root / f"{session_id}.json"

    def save(self, session):
        path = self.path(session["id"])
        path.write_text(json.dumps(session, indent=2), encoding="utf-8")
        return path

    def load(self, session_id):
        return json.loads(self.path(session_id).read_text(encoding="utf-8"))

    def latest(self):
        files = sorted(self.root.glob("*.json"), key=lambda path: path.stat().st_mtime)
        return files[-1].stem if files else None


class Pico:
    def __init__(
        self,
        model_client,
        workspace,
        session_store,
        session=None,
        run_store=None,
        approval_policy="ask",
        max_steps=6,
        max_new_tokens=512,
        depth=0,
        max_depth=1,
        read_only=False,
        shell_env_allowlist=None,
        secret_env_names=None,
        feature_flags=None,
        skills_root=None,
        skills_budget=skillslib.DEFAULT_SKILLS_BUDGET,
        sticky_release_miss_rounds=skillslib.DEFAULT_STICKY_RELEASE_MISS_ROUNDS,
        sandbox_config=None,
    ):
        self.model_client = model_client
        self.workspace = workspace
        self.root = Path(workspace.repo_root)
        self.session_store = session_store
        self.approval_policy = approval_policy
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens
        self.depth = depth
        self.max_depth = max_depth
        self.read_only = read_only
        self.shell_env_allowlist = tuple(shell_env_allowlist or DEFAULT_SHELL_ENV_ALLOWLIST)
        self.secret_env_names = {str(name).upper() for name in (secret_env_names or ())}
        self.feature_flags = dict(DEFAULT_FEATURE_FLAGS)
        if feature_flags:
            self.feature_flags.update({str(key): bool(value) for key, value in feature_flags.items()})
        self.sandbox_config = normalize_config(sandbox_config)
        self.skills_root = Path(skills_root) if skills_root else (self.root / skillslib.DEFAULT_SKILLS_ROOT)
        self.skills_budget = max(0, int(skills_budget))
        self.sticky_release_miss_rounds = max(1, int(sticky_release_miss_rounds))
        self.run_store = run_store or RunStore(Path(workspace.repo_root) / ".pico" / "runs")
        self.session = session or {
            "id": datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6],
            "created_at": now(),
            "workspace_root": workspace.repo_root,
            "history": [],
            "memory": memorylib.default_memory_state(),
        }
        self._ensure_session_shape()
        self.memory = memorylib.LayeredMemory(
            self.session.setdefault("memory", memorylib.default_memory_state()),
            workspace_root=self.root,
        )
        self.session["memory"] = self.memory.to_dict()
        self.tools = self.build_tools()
        self.prefix_state = self.build_prefix()
        self.prefix = self.prefix_state.text
        self.context_manager = ContextManager(self)
        self.resume_state = self.evaluate_resume_state()
        self.session_path = self.session_store.save(self.session)
        self.current_task_state = None
        self.current_run_dir = None
        self.last_prompt_metadata = {}
        self.last_completion_metadata = {}
        self.last_durable_promotions = []
        self.last_durable_rejections = []
        self.last_durable_superseded = []
        self._last_tool_result_metadata = {}
        self._last_prefix_refresh = {
            "workspace_changed": False,
            "prefix_changed": False,
        }
        self.active_skills = []
        self.available_skills_block = ""
        self.active_skills_block = ""
        self._skills_library = []
        self._skills_library_diag = {}
        self._skills_turn_override = {}
        self.last_skills_diagnostics = {
            "skill_scan_count": 0,
            "skill_proposed_count": 0,
            "skill_load_count": 0,
            "loaded_skill_names": [],
            "loaded_skill_kinds": [],
            "routing_reject_count": 0,
            "routing_reject_reasons": {},
            "descriptor_chars_total": 0,
            "loaded_skill_body_chars": 0,
            "injected_skill_chars": 0,
            "multi_skill_load": False,
            "sticky_kept_count": 0,
            "sticky_released_count": 0,
            "invalid_descriptor_count": 0,
            "missing_skill_file_count": 0,
            "permission_reject_count": 0,
            "permission_reject_reasons": {},
            "selection_schema_invalid": False,
            "selection_parse_failed": False,
            "skills_budget_chars": int(self.skills_budget),
            "skills_index_chars": 0,
            "skills_detail_chars": 0,
            "skills_detail_budget_reject_count": 0,
            "skills_section_position": "after_prefix",
            "index_missing": False,
            "index_invalid": False,
        }
        self.run_skills_diagnostics = dict(self.last_skills_diagnostics)

    @classmethod
    def from_session(cls, model_client, workspace, session_store, session_id, **kwargs):
        return cls(
            model_client=model_client,
            workspace=workspace,
            session_store=session_store,
            session=session_store.load(session_id),
            **kwargs,
        )

    def _ensure_session_shape(self):
        self.session.setdefault("history", [])
        self.session.setdefault("memory", memorylib.default_memory_state())
        self.session["skill_runtime"] = skillslib.normalize_skill_runtime_state(
            self.session.get("skill_runtime")
        )
        checkpoints = self.session.setdefault("checkpoints", {})
        if not isinstance(checkpoints, dict):
            checkpoints = {}
            self.session["checkpoints"] = checkpoints
        checkpoints.setdefault("current_id", "")
        checkpoints.setdefault("items", {})
        runtime_identity = self.session.setdefault("runtime_identity", {})
        if not isinstance(runtime_identity, dict):
            self.session["runtime_identity"] = {}
        resume_state = self.session.setdefault("resume_state", {})
        if not isinstance(resume_state, dict):
            self.session["resume_state"] = {}

    def current_runtime_identity(self):
        return {
            "session_id": self.session.get("id", ""),
            "cwd": str(self.root),
            "model": str(getattr(self.model_client, "model", "")),
            "model_client": self.model_client.__class__.__name__,
            "approval_policy": self.approval_policy,
            "read_only": bool(self.read_only),
            "max_steps": int(self.max_steps),
            "max_new_tokens": int(self.max_new_tokens),
            "feature_flags": dict(self.feature_flags),
            "sandbox_config": self.sandbox_config.to_dict(),
            "shell_env_allowlist": list(self.shell_env_allowlist),
            "workspace_fingerprint": getattr(getattr(self, "prefix_state", None), "workspace_fingerprint", self.workspace.fingerprint()),
            "tool_signature": self.tool_signature(),
        }

    def checkpoint_state(self):
        self._ensure_session_shape()
        return self.session["checkpoints"]

    def current_checkpoint(self):
        state = self.checkpoint_state()
        checkpoint_id = str(state.get("current_id", "")).strip()
        if not checkpoint_id:
            return None
        return state.get("items", {}).get(checkpoint_id)

    def invalidate_stale_memory(self):
        invalidated = self.memory.invalidate_stale_file_summaries()
        self.session["memory"] = self.memory.to_dict()
        return invalidated

    def evaluate_resume_state(self):
        previous_resume_state = dict(self.session.get("resume_state", {}) or {})
        invalidated = self.invalidate_stale_memory()
        checkpoint = self.current_checkpoint()
        status = CHECKPOINT_NONE_STATUS
        stale_paths = list(invalidated)
        mismatch_fields = []
        if checkpoint:
            if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                status = CHECKPOINT_SCHEMA_MISMATCH_STATUS
            else:
                for item in checkpoint.get("key_files", []):
                    path = str(item.get("path", "")).strip()
                    if not path:
                        continue
                    expected = item.get("freshness")
                    current = memorylib.file_freshness(path, self.root)
                    if expected != current and path not in stale_paths:
                        stale_paths.append(path)
                saved_identity = dict(checkpoint.get("runtime_identity", {}) or self.session.get("runtime_identity", {}) or {})
                current_identity = self.current_runtime_identity()
                identity_keys = (
                    "cwd",
                    "model",
                    "model_client",
                    "approval_policy",
                    "read_only",
                    "max_steps",
                    "max_new_tokens",
                    "feature_flags",
                    "sandbox_config",
                    "shell_env_allowlist",
                    "workspace_fingerprint",
                    "tool_signature",
                )
                for key in identity_keys:
                    if key not in saved_identity:
                        continue
                    if saved_identity.get(key) != current_identity.get(key):
                        mismatch_fields.append(key)
                mismatch_fields.sort()
                if stale_paths:
                    status = CHECKPOINT_PARTIAL_STALE_STATUS
                elif mismatch_fields:
                    status = CHECKPOINT_WORKSPACE_MISMATCH_STATUS
                else:
                    status = CHECKPOINT_FULL_VALID_STATUS

        resume_state = {
            "status": status,
            "stale_paths": stale_paths,
            "runtime_identity_mismatch_fields": mismatch_fields,
            "stale_summary_invalidations": max(
                len(invalidated),
                int(previous_resume_state.get("stale_summary_invalidations", 0))
                if status == CHECKPOINT_PARTIAL_STALE_STATUS
                else 0,
            ),
        }
        self.session["resume_state"] = resume_state
        self.session["runtime_identity"] = self.current_runtime_identity()
        return resume_state
    
    def render_checkpoint_text(self):
        checkpoint = self.current_checkpoint()
        if not checkpoint:
            return ""
        lines = [
            "Task checkpoint:",
            f"- Resume status: {self.resume_state.get('status', CHECKPOINT_NONE_STATUS)}",
            f"- Current goal: {checkpoint.get('current_goal', '-') or '-'}",
            f"- Current blocker: {checkpoint.get('current_blocker', '-') or '-'}",
            f"- Next step: {checkpoint.get('next_step', '-') or '-'}",
        ]
        key_files = [str(item.get("path", "")).strip() for item in checkpoint.get("key_files", []) if str(item.get("path", "")).strip()]
        lines.append(f"- Key files: {', '.join(key_files) or '-'}")
        if checkpoint.get("completed"):
            lines.append("- Completed: " + " | ".join(str(item) for item in checkpoint.get("completed", [])))
        if checkpoint.get("excluded"):
            lines.append("- Excluded: " + " | ".join(str(item) for item in checkpoint.get("excluded", [])))
        if self.resume_state.get("stale_paths"):
            lines.append("- Stale paths: " + ", ".join(self.resume_state["stale_paths"]))
        summary = str(checkpoint.get("summary", "")).strip()
        if summary:
            lines.append(f"- Summary: {summary}")
        return "\n".join(lines)

    @staticmethod
    def remember(bucket, item, limit):
        if not item:
            return
        if item in bucket:
            bucket.remove(item)
        bucket.append(item)
        del bucket[:-limit]

    def build_tools(self):
        return toolkit.build_tool_registry(self)

    def tool_signature(self):
        payload = []
        for name in sorted(self.tools):
            tool = self.tools[name]
            payload.append(
                {
                    "name": name,
                    "schema": tool["schema"],
                    "risky": tool["risky"],
                    "description": tool["description"],
                }
            )
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def build_prefix(self):
        tool_lines = []
        for name, tool in self.tools.items():
            fields = ", ".join(f"{key}: {value}" for key, value in tool["schema"].items())
            risk = "approval required" if tool["risky"] else "safe"
            tool_lines.append(f"- {name}({fields}) [{risk}] {tool['description']}")
        tool_text = "\n".join(tool_lines)
        examples = "\n".join(
            [
                '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
                '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
                '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
                '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
                '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
                "<final>Done.</final>",
            ]
        )
        # prefix 可以理解成 agent 的“工作手册”：
        # 它是谁、工具怎么调用、当前仓库是什么状态，都写在这里。
        text = textwrap.dedent(
            f"""\
            You are pico, a small local coding agent working inside a local repository.

            Rules:
            - Use tools instead of guessing about the workspace.
            - Return exactly one <skills>...</skills>, one <tool>...</tool>, or one <final>...</final>.
            - Tool calls must look like:
              <tool>{{"name":"tool_name","args":{{...}}}}</tool>
            - Skill selection must look like:
              <skills>{{"load_skills":["skill_name"],"reason":"why this skill is needed now"}}</skills>
            - For write_file and patch_file with multi-line text, prefer XML style:
              <tool name="write_file" path="file.py"><content>...</content></tool>
            - Final answers must look like:
              <final>your answer</final>
            - Never invent tool results.
            - Keep answers concise and concrete.
            - If the user asks you to create or update a specific file and the path is clear, use write_file or patch_file instead of repeatedly listing files.
            - Before writing tests for existing code, read the implementation first.
            - When writing tests, match the current implementation unless the user explicitly asked you to change the code.
            - New files should be complete and runnable, including obvious imports.
            - Do not repeat the same tool call with the same arguments if it did not help. Choose a different tool or return a final answer.
            - Required tool arguments must not be empty. Do not call read_file, write_file, patch_file, run_shell, or delegate with args={{}}.

            Tools:
            {tool_text}

            Valid response examples:
            <skills>{{"load_skills":["python_test_debug"],"reason":"The task is a failing pytest workflow and I need the debugging runbook before using tools."}}</skills>
            {examples}

            {self.workspace.text()}
            """
        ).strip()
        return PromptPrefix(
            text=text,
            hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            workspace_fingerprint=self.workspace.fingerprint(),
            tool_signature=self.tool_signature(),
            built_at=now(),
        )

    def _apply_prefix_state(self, prefix_state):
        self.prefix_state = prefix_state
        self.prefix = prefix_state.text

    def refresh_prefix(self, force=False):
        previous_hash = getattr(getattr(self, "prefix_state", None), "hash", None)
        previous_workspace_fingerprint = getattr(getattr(self, "prefix_state", None), "workspace_fingerprint", None)

        # 工作区事实相对稳定，所以这里按整体刷新；
        # 只有这些事实真的变化了，才重建完整 prefix。
        refreshed_workspace = WorkspaceContext.build(self.root)
        refreshed_workspace_fingerprint = refreshed_workspace.fingerprint()
        workspace_changed = force or refreshed_workspace_fingerprint != previous_workspace_fingerprint
        if workspace_changed:
            self.workspace = refreshed_workspace

        prefix_state = self.build_prefix() if workspace_changed or force or previous_hash is None else self.prefix_state
        prefix_changed = force or previous_hash != prefix_state.hash
        if prefix_changed:
            self._apply_prefix_state(prefix_state)

        self._last_prefix_refresh = {
            "workspace_changed": workspace_changed,
            "prefix_changed": prefix_changed,
        }
        return dict(self._last_prefix_refresh)

    def memory_text_core(self):
        return self.memory.render_memory_text()

    def memory_text(self):
        return self.memory_text_core()

    def history_text(self):
        history = self.session["history"]
        if not history:
            return "- empty"

        lines = []
        seen_reads = set()
        recent_start = max(0, len(history) - 6)
        for index, item in enumerate(history):
            recent = index >= recent_start
            if item["role"] == "tool" and item["name"] == "read_file" and not recent:
                path = str(item["args"].get("path", ""))
                if path in seen_reads:
                    continue
                seen_reads.add(path)

            if item["role"] == "tool":
                limit = 900 if recent else 180
                lines.append(f"[tool:{item['name']}] {json.dumps(item['args'], sort_keys=True)}")
                lines.append(clip(item["content"], limit))
            else:
                limit = 900 if recent else 220
                lines.append(f"[{item['role']}] {clip(item['content'], limit)}")

        return clip("\n".join(lines), MAX_HISTORY)

    def feature_enabled(self, name):
        return bool(self.feature_flags.get(str(name), False))

    def prompt(self, user_message):
        prompt, _ = self._build_prompt_and_metadata(user_message)
        return prompt

    def record(self, item):
        self.session["history"].append(item)
        self.session_path = self.session_store.save(self.session)

    def grade_history_item(self, role, content="", tool_name="", tool_metadata=None):
        metadata = dict(tool_metadata or {})
        text = str(content or "").strip()
        if role == "tool":
            status = str(metadata.get("tool_status", "")).strip()
            security = str(metadata.get("security_event_type", "")).strip()
            if status in {"error", "rejected", "partial_success"} or security in {"approval_denied", "read_only_block", "path_escape"}:
                return "critical", "tool_error"
            if bool(metadata.get("workspace_changed", False)):
                return "critical", "workspace_changed"
            return "normal", "regular_history"
        if role == "assistant":
            low = text.lower()
            if "runtime notice" in low or "stopped after" in low:
                return "important", "checkpoint_state"
            if not text:
                return "noise", "duplicate_noise"
            return "normal", "regular_history"
        if role == "user":
            return "important", "current_request"
        if not text:
            return "noise", "duplicate_noise"
        return "normal", "regular_history"

    def compact_tool_result(self, name, args, result, metadata):
        result_text = str(result or "")
        status = str((metadata or {}).get("tool_status", "ok") or "ok")
        code = str((metadata or {}).get("tool_error_code", "")).strip()
        security = str((metadata or {}).get("security_event_type", "")).strip()
        pass_fail = "pass" if status == "ok" else "fail"
        bits = [f"{name} {pass_fail}"]
        if code:
            bits.append(f"code={code}")
        if security:
            bits.append(f"security={security}")
        if status == "partial_success":
            bits.append("partial_success")
        summary = " | ".join(bits)
        return {
            "compact_content": summary,
            "is_compacted": False,
            "raw_chars": len(result_text),
            "compact_chars": len(summary),
        }

    def update_task_compact_memory(self):
        checkpoint = self.current_checkpoint() or {}
        memory_state = self.memory.to_dict()
        architecture_decisions = []
        for note in memory_state.get("episodic_notes", []):
            tags = {str(tag).strip().lower() for tag in note.get("tags", [])}
            source = str(note.get("source", "")).strip().lower()
            if source.startswith("task_compact"):
                continue
            if "decision" in tags or "key-decisions" in tags or source == "key-decisions":
                architecture_decisions.append(str(note.get("text", "")).strip())
        architecture_decisions = [line for line in architecture_decisions if line]
        architecture_decisions = architecture_decisions[-3:]

        recent_tool_items = [item for item in self.session.get("history", []) if item.get("role") == "tool"][-20:]
        modified_files = []
        seen_paths = set()
        key_changes = []
        verification = []
        unresolved_todos = []
        rollback_notes = []
        for item in recent_tool_items:
            for raw_path in item.get("affected_paths", []) or []:
                path = str(raw_path).strip()
                if not path or path in seen_paths:
                    continue
                seen_paths.add(path)
                modified_files.append(path)
            for summary in item.get("diff_summary", []) or []:
                line = str(summary).strip()
                if line and line not in key_changes:
                    key_changes.append(line)
            command = str(item.get("args", {}).get("command", "")).strip()
            if item.get("name") == "run_shell" and command:
                low = command.lower()
                if "pytest" in low or " test" in low or low.startswith("test"):
                    status = str(item.get("tool_status", "ok")).strip() or "ok"
                    verification.append(f"{command} -> {'pass' if status == 'ok' else 'fail'}")
            if str(item.get("grade", "normal")).strip() == "critical":
                rollback_notes.append(
                    f"{item.get('name', 'tool')}: {item.get('grade_reason', 'tool_error')}"
                )

        for history_item in reversed(self.session.get("history", [])):
            if history_item.get("role") not in {"assistant", "user"}:
                continue
            text = str(history_item.get("content", "")).strip()
            if not text:
                continue
            if re.search(r"(?i)\b(todo|to do)\b", text):
                unresolved_todos.append(text)
            if len(unresolved_todos) >= 3:
                break

        unfinished_tasks = []
        next_step = str(checkpoint.get("next_step", "")).strip()
        blocker = str(checkpoint.get("current_blocker", "")).strip()
        if next_step and next_step != "-":
            unfinished_tasks.append(next_step)
        if blocker and blocker != "-":
            unfinished_tasks.append(f"blocker: {blocker}")
        unfinished_tasks.extend(unresolved_todos)
        unfinished_tasks = unfinished_tasks[:4]

        key_constraints = []
        if self.read_only:
            key_constraints.append("read_only workspace")
        key_constraints.append(f"approval_policy={self.approval_policy}")
        key_constraints = [item for item in key_constraints if item]

        rollback_notes = rollback_notes[-3:]
        checkpoint_id = str(checkpoint.get("checkpoint_id", "")).strip() or "none"
        source = f"task_compact:{checkpoint_id}"

        compact_text = "\n".join(
            [
                "Task compact:",
                "Architecture decisions (verbatim):",
                *([f"- {line}" for line in architecture_decisions] or ["- none"]),
                "Modified files and key changes:",
                *([f"- {line}" for line in modified_files] or ["- files: none"]),
                *([f"- {line}" for line in key_changes[:4]] or ["- changes: none"]),
                "Verification status (pass/fail):",
                *([f"- {line}" for line in verification[-3:]] or ["- unknown"]),
                "Unfinished tasks:",
                *([f"- {line}" for line in unfinished_tasks] or ["- none"]),
                "Key constraints:",
                *([f"- {line}" for line in key_constraints] or ["- none"]),
                "Rollback notes:",
                *([f"- {line}" for line in rollback_notes] or ["- none"]),
                "Provenance:",
                f"- checkpoint_id: {checkpoint_id}",
                f"- scanned_tool_events: {len(recent_tool_items)}",
            ]
        )
        self.memory.append_note(
            compact_text,
            tags=("task_compact", "decision", "constraint", "todo", "rollback"),
            source=source,
            kind="process",
        )
        self.session["memory"] = self.memory.to_dict()

    @staticmethod
    def looks_sensitive_env_name(name):
        upper = str(name).upper()
        return any(upper == marker or upper.endswith(marker) or upper.endswith(f"_{marker}") for marker in SENSITIVE_ENV_NAME_MARKERS)

    def is_secret_env_name(self, name):
        upper = str(name).upper()
        return upper in self.secret_env_names or self.looks_sensitive_env_name(upper)

    def configured_secret_env_items(self):
        items = [
            (name, value)
            for name, value in os.environ.items()
            if str(name).upper() in self.secret_env_names and value
        ]
        items.sort(key=lambda item: item[0])
        return items

    def detected_secret_env_items(self):
        items = [
            (name, value)
            for name, value in os.environ.items()
            if self.is_secret_env_name(name) and value
        ]
        items.sort(key=lambda item: item[0])
        return items

    def secret_env_summary(self):
        names = [name for name, _ in self.configured_secret_env_items()]
        return {
            "secret_env_count": len(names),
            "secret_env_names": names,
        }

    def detected_secret_env_summary(self):
        names = [name for name, _ in self.detected_secret_env_items()]
        return {
            "secret_env_count": len(names),
            "secret_env_names": names,
        }

    def redact_text(self, text):
        text = str(text)
        for _, value in sorted(self.detected_secret_env_items(), key=lambda item: len(item[1]), reverse=True):
            text = text.replace(value, REDACTED_VALUE)
        return text

    def redact_artifact(self, value, key=None):
        if key and self.is_secret_env_name(key):
            return REDACTED_VALUE
        if isinstance(value, dict):
            return {
                str(item_key): self.redact_artifact(item_value, key=item_key)
                for item_key, item_value in value.items()
            }
        if isinstance(value, list):
            return [self.redact_artifact(item, key=key) for item in value]
        if isinstance(value, tuple):
            return [self.redact_artifact(item, key=key) for item in value]
        if isinstance(value, str):
            redacted = self.redact_text(value)
            return redacted
        return value

    def sanitize_tool_output(self, text):
        """Remove secrets/internal paths before any clipping reaches model context."""
        text = self.redact_text(text)
        replacements = {
            str(self.run_store.root): "<pico-runs>",
            str(self.root / ".pico" / "runs"): "<pico-runs>",
        }
        for raw, replacement in replacements.items():
            if not raw:
                continue
            variants = {raw, raw.replace("\\", "/")}
            for variant in variants:
                text = text.replace(variant, replacement)
        return text

    def shell_env(self):
        env = {
            name: os.environ[name]
            for name in self.shell_env_allowlist
            if name in os.environ
        }
        env["PWD"] = str(self.root)
        if "PATH" not in env and os.environ.get("PATH"):
            env["PATH"] = os.environ["PATH"]
        if os.name == "nt":
            system_root = (
                os.environ.get("SystemRoot")
                or os.environ.get("SYSTEMROOT")
                or os.environ.get("WINDIR")
                or r"C:\Windows"
            )
            if "SystemRoot" not in env:
                env["SystemRoot"] = system_root
            if "SYSTEMROOT" not in env:
                env["SYSTEMROOT"] = system_root
            if "WINDIR" not in env:
                env["WINDIR"] = system_root
            comspec = (
                os.environ.get("ComSpec")
                or os.environ.get("COMSPEC")
                or str(Path(system_root) / "System32" / "cmd.exe")
            )
            if "ComSpec" not in env:
                env["ComSpec"] = comspec
            if "COMSPEC" not in env:
                env["COMSPEC"] = comspec
            if "PATHEXT" not in env and os.environ.get("PATHEXT"):
                env["PATHEXT"] = os.environ["PATHEXT"]
        return env

    def recent_tool_names(self, limit=12):
        names = []
        for item in reversed(self.session.get("history", [])):
            if item.get("role") != "tool":
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            names.append(name.lower())
            if len(names) >= int(limit):
                break
        return list(reversed(names))

    def skills_diagnostics(self):
        payload = dict(self.last_skills_diagnostics or {})
        payload.setdefault("skill_scan_count", 0)
        payload.setdefault("skill_proposed_count", 0)
        payload.setdefault("skill_load_count", 0)
        payload.setdefault("loaded_skill_names", [])
        payload.setdefault("loaded_skill_kinds", [])
        payload.setdefault("routing_reject_count", 0)
        payload.setdefault("routing_reject_reasons", {})
        payload.setdefault("descriptor_chars_total", 0)
        payload.setdefault("loaded_skill_body_chars", 0)
        payload.setdefault("injected_skill_chars", 0)
        payload.setdefault("multi_skill_load", False)
        payload.setdefault("sticky_kept_count", 0)
        payload.setdefault("sticky_released_count", 0)
        payload.setdefault("invalid_descriptor_count", 0)
        payload.setdefault("missing_skill_file_count", 0)
        payload.setdefault("permission_reject_count", 0)
        payload.setdefault("permission_reject_reasons", {})
        payload.setdefault("selection_schema_invalid", False)
        payload.setdefault("selection_parse_failed", False)
        payload.setdefault("skills_budget_chars", int(self.skills_budget))
        payload.setdefault("skills_index_chars", 0)
        payload.setdefault("skills_detail_chars", 0)
        payload.setdefault("skills_detail_budget_reject_count", 0)
        payload.setdefault("skills_section_position", "after_prefix")
        payload.setdefault("index_missing", False)
        payload.setdefault("index_invalid", False)
        return payload

    def _merge_skills_diagnostics(self, base, update):
        merged = dict(base or {})
        incoming = dict(update or {})
        if not merged:
            return dict(incoming)
        if not incoming:
            return dict(merged)

        max_fields = {
            "skill_scan_count",
            "skill_proposed_count",
            "skill_load_count",
            "descriptor_chars_total",
            "loaded_skill_body_chars",
            "injected_skill_chars",
            "skills_budget_chars",
            "skills_index_chars",
            "skills_detail_chars",
        }
        sum_fields = {
            "routing_reject_count",
            "sticky_kept_count",
            "sticky_released_count",
            "permission_reject_count",
            "invalid_descriptor_count",
            "missing_skill_file_count",
        }
        max_count_fields = {
            "skills_detail_budget_reject_count",
        }
        bool_or_fields = {
            "multi_skill_load",
            "selection_schema_invalid",
            "selection_parse_failed",
            "index_missing",
            "index_invalid",
        }
        list_union_fields = {
            "active_skill_names",
            "loaded_skill_names",
            "loaded_skill_kinds",
        }
        dict_sum_fields = {
            "routing_reject_reasons",
            "permission_reject_reasons",
        }

        for field in max_fields:
            merged[field] = max(int(merged.get(field, 0) or 0), int(incoming.get(field, 0) or 0))
        for field in sum_fields:
            merged[field] = int(merged.get(field, 0) or 0) + int(incoming.get(field, 0) or 0)
        for field in max_count_fields:
            merged[field] = max(int(merged.get(field, 0) or 0), int(incoming.get(field, 0) or 0))
        for field in bool_or_fields:
            merged[field] = bool(merged.get(field, False) or incoming.get(field, False))
        for field in list_union_fields:
            values = []
            for item in list(merged.get(field, []) or []) + list(incoming.get(field, []) or []):
                text = str(item).strip()
                if text and text not in values:
                    values.append(text)
            merged[field] = values
        for field in dict_sum_fields:
            bucket = {}
            for source in (merged.get(field, {}) or {}, incoming.get(field, {}) or {}):
                for key, value in dict(source).items():
                    name = str(key).strip()
                    if not name:
                        continue
                    bucket[name] = int(bucket.get(name, 0)) + int(value or 0)
            merged[field] = bucket
        if incoming.get("skills_section_position"):
            merged["skills_section_position"] = incoming.get("skills_section_position")
        return merged

    def _accumulate_run_skills_diagnostics(self, update):
        self.run_skills_diagnostics = self._merge_skills_diagnostics(self.run_skills_diagnostics, update)
        return dict(self.run_skills_diagnostics)

    def skills_section_payload(self):
        return {
            "available_block": str(self.available_skills_block or ""),
            "active_block": str(self.active_skills_block or ""),
            "names": [str(item.get("name", "")) for item in self.active_skills if str(item.get("name", ""))],
            "budget_chars": int(self.skills_budget),
        }

    def skills_section_text(self):
        blocks = [str(self.available_skills_block or "").strip()]
        active = str(self.active_skills_block or "").strip()
        if active:
            blocks.append(active)
        return "\n\n".join(block for block in blocks if block).strip()

    def _set_skills_state(self, *, library, library_diag, active_skills, route_diag):
        self._skills_library = list(library or [])
        self._skills_library_diag = dict(library_diag or {})
        self.active_skills = list(active_skills or [])
        self.available_skills_block = skillslib.render_available_skills_index(self._skills_library)
        self.active_skills_block = skillslib.render_active_skills_block(self.active_skills)
        self.last_skills_diagnostics = {
            "skill_scan_count": int(route_diag.get("skill_scan_count", 0)),
            "skill_proposed_count": int(route_diag.get("skill_proposed_count", 0)),
            "skill_load_count": int(route_diag.get("skill_load_count", 0)),
            "loaded_skill_names": list(route_diag.get("loaded_skill_names", [])),
            "loaded_skill_kinds": list(route_diag.get("loaded_skill_kinds", [])),
            "routing_reject_count": int(route_diag.get("routing_reject_count", 0)),
            "routing_reject_reasons": dict(route_diag.get("routing_reject_reasons", {}) or {}),
            "descriptor_chars_total": int(library_diag.get("descriptor_chars_total", 0)),
            "loaded_skill_body_chars": int(route_diag.get("loaded_skill_body_chars", 0)),
            "injected_skill_chars": int(len(self.active_skills_block)),
            "multi_skill_load": bool(route_diag.get("multi_skill_load", False)),
            "sticky_kept_count": int(route_diag.get("sticky_kept_count", 0)),
            "sticky_released_count": int(route_diag.get("sticky_released_count", 0)),
            "invalid_descriptor_count": int(library_diag.get("invalid_descriptor_count", 0)),
            "missing_skill_file_count": int(library_diag.get("missing_skill_file_count", 0)),
            "permission_reject_count": int(route_diag.get("permission_reject_count", 0)),
            "permission_reject_reasons": dict(route_diag.get("permission_reject_reasons", {}) or {}),
            "selection_schema_invalid": bool(route_diag.get("selection_schema_invalid", False)),
            "selection_parse_failed": bool(route_diag.get("selection_parse_failed", False)),
            "skills_budget_chars": int(self.skills_budget),
            "skills_index_chars": int(len(self.available_skills_block)),
            "skills_detail_chars": int(len(self.active_skills_block)),
            "skills_detail_budget_reject_count": int(route_diag.get("skills_detail_budget_reject_count", 0)),
            "skills_section_position": "after_prefix",
            "index_missing": bool(library_diag.get("index_missing", False)),
            "index_invalid": bool(library_diag.get("index_invalid", False)),
        }
        self._accumulate_run_skills_diagnostics(self.last_skills_diagnostics)

    def _prepare_skills_for_turn(self, user_message):
        if not self.feature_enabled("skills"):
            self.active_skills = []
            self.available_skills_block = "Available skills:\n- disabled"
            self.active_skills_block = ""
            self.last_skills_diagnostics = self.skills_diagnostics()
            self.last_skills_diagnostics.update(
                {
                    "skill_scan_count": 0,
                    "skill_proposed_count": 0,
                    "skill_load_count": 0,
                    "loaded_skill_names": [],
                    "loaded_skill_kinds": [],
                    "routing_reject_count": 0,
                    "routing_reject_reasons": {},
                    "descriptor_chars_total": 0,
                    "loaded_skill_body_chars": 0,
                    "injected_skill_chars": 0,
                    "multi_skill_load": False,
                    "sticky_kept_count": 0,
                    "sticky_released_count": 0,
                    "permission_reject_count": 0,
                    "permission_reject_reasons": {},
                    "selection_schema_invalid": False,
                    "selection_parse_failed": False,
                    "skills_budget_chars": int(self.skills_budget),
                    "skills_index_chars": len(self.available_skills_block),
                    "skills_detail_chars": 0,
                    "skills_detail_budget_reject_count": 0,
                    "skills_section_position": "after_prefix",
                }
            )
            self._accumulate_run_skills_diagnostics(self.last_skills_diagnostics)
            self.session["skill_runtime"] = skillslib.normalize_skill_runtime_state(self.session.get("skill_runtime"))
            return

        library, library_diag = skillslib.load_skill_library(self.skills_root)
        task_summary = str(self.memory.to_dict().get("working", {}).get("task_summary", "")).strip()
        proposed_names = []
        override_user_message = ""
        if isinstance(self._skills_turn_override, dict):
            proposed_names = list(self._skills_turn_override.get("proposed_names", []) or [])
            override_user_message = str(self._skills_turn_override.get("user_message", "")).strip()
        route_result = skillslib.resolve_skills(
            library=library,
            user_message=user_message,
            task_summary=task_summary,
            previous_runtime=self.session.get("skill_runtime", {}),
            recent_tool_names=self.recent_tool_names(),
            proposed_names=proposed_names,
            read_only=self.read_only,
            skills_budget=self.skills_budget,
            sticky_release_miss_rounds=self.sticky_release_miss_rounds,
        )
        self.session["skill_runtime"] = skillslib.normalize_skill_runtime_state(route_result.get("skill_runtime", {}))
        self._set_skills_state(
            library=library,
            library_diag=library_diag,
            active_skills=route_result.get("loaded_skills", []),
            route_diag=dict(route_result.get("diagnostics", {}) or {}),
        )
        if override_user_message and override_user_message == str(user_message).strip():
            self._skills_turn_override = {}

    def apply_skill_selection(self, payload, user_message):
        parsed, error = skillslib.parse_skill_selection(payload)
        if error:
            self.last_skills_diagnostics = self.skills_diagnostics()
            self.last_skills_diagnostics["selection_schema_invalid"] = True
            self._accumulate_run_skills_diagnostics(self.last_skills_diagnostics)
            return False
        library = list(self._skills_library or [])
        library_diag = dict(self._skills_library_diag or {})
        if not library and self.feature_enabled("skills"):
            library, library_diag = skillslib.load_skill_library(self.skills_root)
        task_summary = str(self.memory.to_dict().get("working", {}).get("task_summary", "")).strip()
        route_result = skillslib.resolve_skills(
            library=library,
            user_message=user_message,
            task_summary=task_summary,
            previous_runtime=self.session.get("skill_runtime", {}),
            recent_tool_names=self.recent_tool_names(),
            proposed_names=parsed.get("load_skills", []),
            read_only=self.read_only,
            skills_budget=self.skills_budget,
            sticky_release_miss_rounds=self.sticky_release_miss_rounds,
        )
        self.session["skill_runtime"] = skillslib.normalize_skill_runtime_state(route_result.get("skill_runtime", {}))
        self._set_skills_state(
            library=library,
            library_diag=library_diag,
            active_skills=route_result.get("loaded_skills", []),
            route_diag=dict(route_result.get("diagnostics", {}) or {}),
        )
        self._skills_turn_override = {
            "user_message": str(user_message).strip(),
            "proposed_names": list(parsed.get("load_skills", [])),
        }
        return True

    def prompt_metadata(self, user_message, prompt):
        _, metadata = self._build_prompt_and_metadata(user_message)
        return metadata

    def _build_prompt_and_metadata(self, user_message):
        refresh = self.refresh_prefix()
        self.resume_state = self.evaluate_resume_state()
        self._prepare_skills_for_turn(user_message)
        prompt, metadata = self.context_manager.build(user_message)
        # 这里把“这轮 prompt 是怎么拼出来的”连同缓存相关状态一起记下来，
        # 后面 trace/report 才能解释清楚：为什么这一轮 prefix 变了、缓存有没有命中。
        metadata.update(
            {
                "prefix_chars": len(self.prefix),
                "skills_chars": len(self.skills_section_text()),
                "workspace_chars": len(self.workspace.text()),
                "memory_chars": len(self.memory_text()),
                "history_chars": len(self.history_text()),
                "request_chars": len(user_message),
                "tool_count": len(self.tools),
                "workspace_docs": len(self.workspace.project_docs),
                "recent_commits": len(self.workspace.recent_commits),
                "prefix_hash": self.prefix_state.hash,
                "prompt_cache_key": self.prefix_state.hash,
                "workspace_fingerprint": self.prefix_state.workspace_fingerprint,
                "tool_signature": self.prefix_state.tool_signature,
                "workspace_changed": refresh["workspace_changed"],
                "prefix_changed": refresh["prefix_changed"],
                "prompt_cache_supported": bool(getattr(self.model_client, "supports_prompt_cache", False)),
                "resume_status": self.resume_state.get("status", CHECKPOINT_NONE_STATUS),
                "stale_summary_invalidations": int(self.resume_state.get("stale_summary_invalidations", 0)),
                "stale_paths": list(self.resume_state.get("stale_paths", [])),
                "runtime_identity_mismatch_fields": list(self.resume_state.get("runtime_identity_mismatch_fields", [])),
            }
        )
        metadata_skills = dict(metadata.get("skills_diagnostics", {}) or {})
        merged_skills = self.skills_diagnostics()
        merged_skills.update(metadata_skills)
        merged_skills["injected_skill_chars"] = int(metadata_skills.get("injected_skill_chars", merged_skills.get("injected_skill_chars", 0)))
        metadata["skills_diagnostics"] = merged_skills
        self.last_skills_diagnostics = dict(merged_skills)
        self._accumulate_run_skills_diagnostics(self.last_skills_diagnostics)
        metadata.update(self.detected_secret_env_summary())
        return prompt, metadata

    def emit_trace(self, task_state, event, payload=None):
        payload = self.redact_artifact(payload or {})
        payload["event"] = event
        payload["created_at"] = now()
        # trace 是运行中的逐事件时间线，适合回答“这一轮 agent 到底做了什么”。
        self.run_store.append_trace(task_state, payload)
        return payload

    def capture_workspace_snapshot(self):
        snapshot = {}
        for path in self.root.rglob("*"):
            try:
                relative_parts = path.relative_to(self.root).parts
            except ValueError:
                continue
            if any(part in IGNORED_PATH_NAMES for part in relative_parts):
                continue
            if not path.is_file():
                continue
            try:
                snapshot[path.relative_to(self.root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
            except Exception:
                continue
        return snapshot

    @staticmethod
    def diff_workspace_snapshots(before, after):
        changed_paths = []
        summaries = []
        all_paths = sorted(set(before) | set(after))
        for path in all_paths:
            if before.get(path) == after.get(path):
                continue
            changed_paths.append(path)
            if path not in before:
                summaries.append(f"created:{path}")
            elif path not in after:
                summaries.append(f"deleted:{path}")
            else:
                summaries.append(f"modified:{path}")
        return changed_paths, summaries

    def create_checkpoint(self, task_state, user_message, trigger):
        state = self.checkpoint_state()
        current = self.current_checkpoint()
        checkpoint_id = "ckpt_" + uuid.uuid4().hex[:8]
        key_files = []
        freshness = {}
        for path in self.memory.to_dict()["working"]["recent_files"]:
            file_freshness = memorylib.file_freshness(path, self.root)
            freshness[path] = file_freshness
            key_files.append({"path": path, "freshness": file_freshness})
        checkpoint = {
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": current.get("checkpoint_id", "") if current else "",
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "created_at": now(),
            "current_goal": str(user_message),
            "completed": [task_state.final_answer] if task_state.final_answer else [],
            "excluded": [],
            "current_blocker": "" if str(task_state.stop_reason or "") in ("", "final_answer_returned") else str(task_state.stop_reason),
            "next_step": self.infer_next_step(task_state),
            "key_files": key_files,
            "freshness": freshness,
            "summary": f"{trigger}: {clip(str(user_message), 120)}",
            "runtime_identity": self.current_runtime_identity(),
        }
        state["items"][checkpoint_id] = checkpoint
        state["current_id"] = checkpoint_id
        task_state.checkpoint_id = checkpoint_id
        self.session["runtime_identity"] = checkpoint["runtime_identity"]
        self.session_path = self.session_store.save(self.session)
        return checkpoint

    def infer_next_step(self, task_state):
        if task_state.status == "completed":
            return "No next step recorded."
        if task_state.stop_reason == "step_limit_reached":
            return "Resume from the latest checkpoint and continue the task."
        if task_state.last_tool:
            return f"Decide the next action after {task_state.last_tool}."
        return "Continue the task from the latest checkpoint."

    def update_memory_after_tool(self, name, args, result):
        """把少量高价值工具结果沉淀到 working memory。

        为什么存在：
        并不是每个工具结果都值得长期带进下一轮 prompt。完整结果已经进了
        `history`，这里只挑少量“下一轮大概率还会用到”的事实做提纯，
        例如最近读写过哪些文件、某个文件读出来的短摘要。

        输入 / 输出：
        - 输入：工具名 `name`、参数 `args`、执行结果 `result`
        - 输出：无显式返回值，副作用是更新 `self.memory`

        在 agent 链路里的位置：
        它发生在 `run_tool()` 真正执行完工具之后、下一轮 prompt 组装之前。
        也就是说：工具结果先进入完整历史，再由这个函数择优沉淀成轻量记忆。
        """
        if not self.feature_enabled("memory"):
            return
        path = args.get("path")
        if not path:
            return

        canonical_path = self.memory.canonical_path(path)
        # 不是所有工具结果都进入工作记忆。
        # 读文件会生成摘要；写文件/patch 会让旧摘要失效，因为它们可能过期了。
        if name in {"read_file", "write_file", "patch_file"}:
            self.memory.remember_file(canonical_path)
        if name == "read_file":
            summary = memorylib.summarize_read_result(result)
            self.memory.set_file_summary(canonical_path, summary)
            self.memory.append_note(summary, tags=(canonical_path,), source=canonical_path)
        elif name in {"write_file", "patch_file"}:
            self.memory.invalidate_file_summary(canonical_path)

    def note_tool(self, name, args, result):
        self.update_memory_after_tool(name, args, result)

    def record_process_note_for_tool(self, name, metadata):
        status = str(metadata.get("tool_status", "")).strip()
        if status not in {"partial_success", "error", "rejected"}:
            return
        affected_paths = [str(path).strip() for path in metadata.get("affected_paths", []) if str(path).strip()]
        path_text = ", ".join(affected_paths) or "workspace"
        if status == "partial_success":
            text = f"{name} partial_success on {path_text}; inspect diff before retry"
        elif status == "error":
            text = f"{name} error on {path_text}; check the failure before retry"
        else:
            text = f"{name} rejected; choose a different action before retry"
        tags = ["process", status, *affected_paths]
        self.memory.append_note(text, tags=tuple(tags), source=name, kind="process")
        self.session["memory"] = self.memory.to_dict()

    def reject_durable_reason(self, note_text):
        text = str(note_text or "").strip()
        lowered = text.lower()
        if not text:
            return "empty"
        if REDACTED_VALUE in text or SECRET_SHAPED_TEXT_PATTERN.search(text):
            return "secret_shaped"
        checkpoint_like_prefixes = (
            "current goal",
            "current blocker",
            "next step",
            "current phase",
            "key files",
            "freshness",
            "当前目标",
            "当前卡点",
            "下一步",
            "当前阶段",
            "关键文件",
            "已完成",
            "已排除",
        )
        if any(lowered.startswith(prefix) for prefix in checkpoint_like_prefixes):
            return "transient_task_state"
        if re.search(r"(?i)\b(stdout|stderr|traceback|exit_code)\b", text) or len(text) > 220:
            return "noisy_output"
        return ""

    def extract_durable_promotions(self, user_message, final_answer):
        user_text = str(user_message or "")
        if not (DURABLE_MEMORY_INTENT_PATTERN.search(user_text) or DURABLE_MEMORY_INTENT_ZH_PATTERN.search(user_text)):
            return [], []
        promotions = []
        rejections = []
        for line in str(final_answer or "").splitlines():
            text = line.strip()
            if not text or REDACTED_VALUE in text:
                continue
            for topic, pattern in DURABLE_MEMORY_LINE_PATTERNS:
                match = pattern.match(text)
                if not match:
                    continue
                note_text = match.group(1).strip()
                if note_text:
                    reason = self.reject_durable_reason(note_text)
                    if reason:
                        rejections.append(f"{topic}:{reason}")
                        break
                    promotions.append((topic, note_text))
                break
        return promotions, rejections

    def promote_durable_memory(self, user_message, final_answer):
        promotions, rejections = self.extract_durable_promotions(user_message, final_answer)
        promoted, superseded = self.memory.promote_durable(promotions)
        self.session["memory"] = self.memory.to_dict()
        self.last_durable_promotions = promoted
        self.last_durable_rejections = rejections
        self.last_durable_superseded = superseded
        return promoted, rejections, superseded

    def ask(self, user_message):
        """执行一次完整的 agent 回合，直到产出最终答案或命中停止条件。

        为什么存在：
        `ask()` 是整个 runtime 的总调度器。它把“用户提一个请求”扩展成一条
        可持续推进的控制循环：记录会话、组 prompt、调用模型、执行工具、
        写 trace/report、更新状态，直到模型给出最终答案或系统主动停下。

        输入 / 输出：
        - 输入：`user_message`，即用户这一次的任务描述
        - 输出：字符串形式的最终回答；如果中途达到步数上限或重试上限，
          返回的是一条停止原因说明

        在 agent 链路里的位置：
        它是 CLI 和底层工具/模型之间的核心桥梁。CLI 收到用户输入后基本只做
        一件事：调用 `agent.ask()`。而 `ask()` 内部再去驱动 `ContextManager`
        组 prompt、`model_client.complete()` 调模型、`run_tool()` 执行动作。
        如果新人想理解 pico 是怎么“从一句话跑成一个 agent 流程”的，
        这里就是最关键的入口。
        """
        run_started_at = time.monotonic()
        self.memory.set_task_summary(user_message)
        self.run_skills_diagnostics = self.skills_diagnostics()
        user_grade, user_grade_reason = self.grade_history_item("user", content=user_message)
        self.record(
            {
                "role": "user",
                "content": user_message,
                "created_at": now(),
                "grade": user_grade,
                "grade_reason": user_grade_reason,
            }
        )
        self.update_task_compact_memory()

        task_state = TaskState.create(run_id=self.new_run_id(), task_id=self.new_task_id(), user_request=user_message)
        task_state.resume_status = self.resume_state.get("status", CHECKPOINT_NONE_STATUS)
        self.current_task_state = task_state
        self.current_run_dir = self.run_store.start_run(task_state)
        self.emit_trace(
            task_state,
            "run_started",
            {
                "task_id": task_state.task_id,
                "user_request": clip(user_message, 300),
            },
        )

        tool_steps = 0
        attempts = 0
        max_attempts = max(self.max_steps * 3, self.max_steps + 4)

        # 这是 agent 的主循环，可以按“感知 -> 决策 -> 行动 -> 记录”来理解：
        # 1. 感知：重新组 prompt，把当前状态整理给模型看
        # 2. 决策：让模型返回一个工具调用，或一个最终答案
        # 3. 行动：如果是工具调用，就执行工具
        # 4. 记录：把结果写回 history / task_state / trace / memory
        # 然后进入下一轮，直到停机条件满足
        while tool_steps < self.max_steps and attempts < max_attempts:
            attempts += 1
            task_state.record_attempt()
            self.run_store.write_task_state(task_state)
            prompt_started_at = time.monotonic()
            prompt, prompt_metadata = self._build_prompt_and_metadata(user_message)
            self.emit_trace(
                task_state,
                "prompt_built",
                {
                    "prompt_metadata": prompt_metadata,
                    "duration_ms": int((time.monotonic() - prompt_started_at) * 1000),
                },
            )
            if prompt_metadata.get("resume_status") == CHECKPOINT_PARTIAL_STALE_STATUS:
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="freshness_mismatch")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "freshness_mismatch",
                    },
                )
            elif prompt_metadata.get("resume_status") == CHECKPOINT_WORKSPACE_MISMATCH_STATUS:
                self.emit_trace(
                    task_state,
                    "runtime_identity_mismatch",
                    {
                        "fields": list(prompt_metadata.get("runtime_identity_mismatch_fields", [])),
                    },
                )
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="workspace_mismatch")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "workspace_mismatch",
                    },
                )
            if prompt_metadata.get("budget_reductions"):
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="context_reduction")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "context_reduction",
                    },
                )
            self.emit_trace(
                task_state,
                "model_requested",
                {
                    "attempts": task_state.attempts,
                    "tool_steps": task_state.tool_steps,
                    "prompt_cache_key": prompt_metadata.get("prompt_cache_key"),
                },
            )
            prompt_cache_key = None
            prompt_cache_retention = None
            if getattr(self.model_client, "supports_prompt_cache", False):
                # 只有后端明确支持时，才把稳定前缀的 hash 作为 cache key 发出去。
                prompt_cache_key = prompt_metadata.get("prompt_cache_key")
                prompt_cache_retention = "in_memory"
            model_started_at = time.monotonic()
            raw = self.model_client.complete(
                prompt,
                self.max_new_tokens,
                prompt_cache_key=prompt_cache_key,
                prompt_cache_retention=prompt_cache_retention,
            )
            completion_metadata = dict(getattr(self.model_client, "last_completion_metadata", {}) or {})
            if completion_metadata:
                # 把后端返回的 usage/cache 统计并回 prompt_metadata，
                # 方便统一写入 report 和 trace。
                prompt_metadata.update(completion_metadata)
            self.last_completion_metadata = completion_metadata
            self.last_prompt_metadata = prompt_metadata
            kind, payload = self.parse(raw)
            self.emit_trace(
                task_state,
                "model_parsed",
                {
                    "kind": kind,
                    "completion_metadata": completion_metadata,
                    "duration_ms": int((time.monotonic() - model_started_at) * 1000),
                },
            )

            if kind == "tool":
                tool_steps += 1
                name = payload.get("name", "")
                args = payload.get("args", {})
                task_state.record_tool(name)
                tool_started_at = time.monotonic()
                result = self.run_tool(name, args)
                compact_fields = self.compact_tool_result(name, args, result, self._last_tool_result_metadata)
                tool_grade, tool_grade_reason = self.grade_history_item(
                    "tool",
                    content=result,
                    tool_name=name,
                    tool_metadata=self._last_tool_result_metadata,
                )
                self.record(
                    {
                        "role": "tool",
                        "name": name,
                        "args": args,
                        "content": result,
                        "created_at": now(),
                        "grade": tool_grade,
                        "grade_reason": tool_grade_reason,
                        **dict(self._last_tool_result_metadata or {}),
                        **compact_fields,
                    }
                )
                self.update_task_compact_memory()
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "tool_executed",
                    {
                        "name": name,
                        "args": args,
                        "result": clip(result, 500),
                        "duration_ms": int((time.monotonic() - tool_started_at) * 1000),
                        **dict(self._last_tool_result_metadata or {}),
                    },
                )
                checkpoint = self.create_checkpoint(task_state, user_message, trigger="tool_executed")
                self.run_store.write_task_state(task_state)
                self.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "tool_executed",
                    },
                )
                continue

            if kind == "skills":
                selected_names = []
                if isinstance(payload, dict):
                    selected_names = [
                        str(name).strip()
                        for name in list(payload.get("load_skills", []) or [])
                        if str(name).strip()
                    ]
                if selected_names == [str(item.get("name", "")).strip() for item in self.active_skills]:
                    kind = "retry"
                    payload = self.retry_notice("requested skills are already loaded")
                else:
                    self.apply_skill_selection(payload, user_message)
                    self.run_store.write_task_state(task_state)
                    self.emit_trace(
                        task_state,
                        "skills_selected",
                        {
                            "requested": selected_names,
                            "loaded": list(self.last_skills_diagnostics.get("loaded_skill_names", [])),
                            "routing_reject_reasons": dict(self.last_skills_diagnostics.get("routing_reject_reasons", {}) or {}),
                            "permission_reject_reasons": dict(self.last_skills_diagnostics.get("permission_reject_reasons", {}) or {}),
                            "skills_detail_budget_reject_count": int(self.last_skills_diagnostics.get("skills_detail_budget_reject_count", 0)),
                        },
                    )
                    continue

            if kind == "skills_invalid":
                self.last_skills_diagnostics = self.skills_diagnostics()
                reason = str((payload or {}).get("reason", "")).strip()
                if reason == "selection_parse_failed":
                    self.last_skills_diagnostics["selection_parse_failed"] = True
                    payload = self.retry_notice("model returned malformed skills JSON")
                else:
                    self.last_skills_diagnostics["selection_schema_invalid"] = True
                    payload = self.retry_notice("skills payload must include load_skills and reason")
                self._accumulate_run_skills_diagnostics(self.last_skills_diagnostics)
                kind = "retry"

            if kind == "retry":
                retry_grade, retry_grade_reason = self.grade_history_item("assistant", content=payload)
                self.record(
                    {
                        "role": "assistant",
                        "content": payload,
                        "created_at": now(),
                        "grade": retry_grade,
                        "grade_reason": retry_grade_reason,
                    }
                )
                self.run_store.write_task_state(task_state)
                continue

            final = (payload or raw).strip()
            final_grade, final_grade_reason = self.grade_history_item("assistant", content=final)
            self.record(
                {
                    "role": "assistant",
                    "content": final,
                    "created_at": now(),
                    "grade": final_grade,
                    "grade_reason": final_grade_reason,
                }
            )
            self.update_task_compact_memory()
            task_state.finish_success(final)
            self.promote_durable_memory(user_message, final)
            checkpoint = self.create_checkpoint(task_state, user_message, trigger="run_finished")
            self.run_store.write_task_state(task_state)
            self.emit_trace(
                task_state,
                "checkpoint_created",
                {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "run_finished",
                },
            )
            self.emit_trace(
                task_state,
                "run_finished",
                {
                    "status": task_state.status,
                    "stop_reason": task_state.stop_reason,
                    "final_answer": final,
                    "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
                },
            )
            self.run_store.write_report(task_state, self.redact_artifact(self.build_report(task_state)))
            return final

        if attempts >= max_attempts and tool_steps < self.max_steps:
            final = "Stopped after too many malformed model responses without a valid tool call or final answer."
            task_state.stop_retry_limit(final)
        else:
            final = "Stopped after reaching the step limit without a final answer."
            task_state.stop_step_limit(final)
        stop_grade, stop_grade_reason = self.grade_history_item("assistant", content=final)
        self.record(
            {
                "role": "assistant",
                "content": final,
                "created_at": now(),
                "grade": stop_grade,
                "grade_reason": stop_grade_reason,
            }
        )
        self.update_task_compact_memory()
        self.promote_durable_memory(user_message, final)
        self.run_store.write_task_state(task_state)
        checkpoint = self.create_checkpoint(task_state, user_message, trigger=task_state.stop_reason or "run_stopped")
        self.emit_trace(
            task_state,
            "checkpoint_created",
            {
                "checkpoint_id": checkpoint["checkpoint_id"],
                "trigger": task_state.stop_reason or "run_stopped",
            },
        )
        self.emit_trace(
            task_state,
            "run_finished",
            {
                "status": task_state.status,
                "stop_reason": task_state.stop_reason,
                "final_answer": final,
                "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
            },
        )
        self.run_store.write_report(task_state, self.redact_artifact(self.build_report(task_state)))
        return final

    def run_tool(self, name, args):
        """执行一次工具调用，并在执行前后套上完整护栏。

        为什么存在：
        在 agent 系统里，真正危险的不是“模型会不会想调用工具”，而是
        “平台有没有在执行前把边界守住”。这个函数就是工具层的总闸口：
        所有工具调用都必须先经过它，不能让模型直接碰到底层函数。

        输入 / 输出：
        - 输入：工具名 `name`，参数字典 `args`
        - 输出：字符串结果。无论是成功结果还是错误信息，都会统一返回文本，
          这样模型下一轮都能继续消费这份反馈。

        在 agent 链路里的位置：
        它位于 `ask()` 的“模型决定要调用工具”之后，是控制循环里真正把模型
        意图落到外部世界的一步。因此这里串起了几乎所有安全与可控设计：
        工具是否存在、参数是否合法、是否重复、是否需要审批、执行结果是否裁剪、
        是否需要回写记忆。
        """
        # 工具执行不是“直接调函数”，而是一条带护栏的流水线：
        # 工具是否存在 -> 参数是否合法 -> 是否重复调用 -> 是否通过审批
        # -> 真正执行 -> 更新记忆。
        tool = self.tools.get(name)
        if tool is None:
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "unknown_tool",
                "security_event_type": "",
                "risk_level": "high",
                "read_only": False,
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: unknown tool '{name}'"
        try:
            self.validate_tool(name, args)
        except Exception as exc:
            example = self.tool_example(name)
            message = f"error: invalid arguments for {name}: {exc}"
            if example:
                message += f"\nexample: {example}"
            security_event_type = "path_escape" if "path escapes workspace" in str(exc) else ""
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "invalid_arguments",
                "security_event_type": security_event_type,
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return message
        if self.repeated_tool_call(name, args):
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "repeated_identical_call",
                "security_event_type": "",
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
            }
            return f"error: repeated identical tool call for {name}; choose a different tool or return a final answer"
        sandbox_decision = None
        sandbox_metadata = {}
        approval_reasons = []
        if name == "run_shell":
            sandbox_decision = evaluate_shell(
                str(args.get("command", "")),
                read_only=self.read_only,
                config=self.sandbox_config,
                repo_root=self.root,
            )
            sandbox_metadata = sandbox_decision.to_metadata()
            approval_reasons.extend(sandbox_metadata.get("sandbox_reasons", []))
            if sandbox_decision.action == SANDBOX_ACTION_DENY:
                self._last_tool_result_metadata = {
                    "tool_status": "rejected",
                    "tool_error_code": "sandbox_denied",
                    "security_event_type": "read_only_block" if self.read_only else "sandbox_denied",
                    "risk_level": "high",
                    "read_only": False,
                    "affected_paths": [],
                    "workspace_changed": False,
                    "diff_summary": [],
                    **sandbox_metadata,
                }
                return f"error: sandbox denied run_shell: {', '.join(sandbox_metadata.get('sandbox_reasons', []))}"
        force_prompt = bool(sandbox_decision and sandbox_decision.action == SANDBOX_ACTION_ASK)
        enforce_read_only = not (name == "run_shell")
        if tool["risky"] and not self.approve(
            name,
            args,
            reasons=approval_reasons,
            force_prompt=force_prompt,
            enforce_read_only=enforce_read_only,
        ):
            self._last_tool_result_metadata = {
                "tool_status": "rejected",
                "tool_error_code": "approval_denied",
                "security_event_type": "read_only_block" if self.read_only else "approval_denied",
                "risk_level": "high",
                "read_only": False,
                "affected_paths": [],
                "workspace_changed": False,
                "diff_summary": [],
                **sandbox_metadata,
            }
            return f"error: approval denied for {name}"
        before_snapshot = self.capture_workspace_snapshot() if tool["risky"] else {}
        after_snapshot = before_snapshot
        try:
            raw_result = tool["run"](args)
            result = clip(self.sanitize_tool_output(raw_result))
            after_snapshot = self.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = self.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)
            tool_status = "ok"
            tool_error_code = ""
            if name == "run_shell":
                match = re.search(r"exit_code:\s*(-?\d+)", result)
                exit_code = int(match.group(1)) if match else 0
                if exit_code != 0 and workspace_changed:
                    tool_status = "partial_success"
                    tool_error_code = "tool_partial_success"
                elif exit_code != 0:
                    tool_status = "error"
                    tool_error_code = "tool_failed"
            self.update_memory_after_tool(name, args, result)
            self._last_tool_result_metadata = {
                "tool_status": tool_status,
                "tool_error_code": tool_error_code,
                "security_event_type": "",
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": affected_paths,
                "workspace_changed": workspace_changed,
                "workspace_fingerprint": self.workspace.fingerprint(),
                "diff_summary": diff_summary,
                **sandbox_metadata,
            }
            self.record_process_note_for_tool(name, self._last_tool_result_metadata)
            return result
        except Exception as exc:
            after_snapshot = self.capture_workspace_snapshot() if tool["risky"] else before_snapshot
            affected_paths, diff_summary = self.diff_workspace_snapshots(before_snapshot, after_snapshot)
            workspace_changed = bool(affected_paths)
            security_event_type = "path_escape" if "path escapes workspace" in str(exc) else ""
            self._last_tool_result_metadata = {
                "tool_status": "partial_success" if workspace_changed else "error",
                "tool_error_code": "tool_partial_success" if workspace_changed else "tool_failed",
                "security_event_type": security_event_type,
                "risk_level": "high" if tool["risky"] else "low",
                "read_only": not tool["risky"],
                "affected_paths": affected_paths,
                "workspace_changed": workspace_changed,
                "workspace_fingerprint": self.workspace.fingerprint(),
                "diff_summary": diff_summary,
                **sandbox_metadata,
            }
            self.record_process_note_for_tool(name, self._last_tool_result_metadata)
            return self.sanitize_tool_output(f"error: tool {name} failed: {exc}")

    def repeated_tool_call(self, name, args):
        # agent 很常见的一种坏循环，是在没有新信息的情况下反复发起同一调用。
        # 这里提前挡掉最简单的这种循环。
        tool_events = [item for item in self.session["history"] if item["role"] == "tool"]
        if len(tool_events) < 2:
            return False
        recent = tool_events[-2:]
        return all(item["name"] == name and item["args"] == args for item in recent)

    @staticmethod
    def new_task_id():
        return "task_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    @staticmethod
    def new_run_id():
        return "run_" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]

    def build_report(self, task_state):
        prompt_metadata = dict(self.last_prompt_metadata or {})
        prompt_metadata["skills_diagnostics"] = self._merge_skills_diagnostics(
            dict(prompt_metadata.get("skills_diagnostics", {}) or {}),
            dict(self.run_skills_diagnostics or {}),
        )
        # report 是一次运行的最终摘要；
        # 和 trace 的区别在于，trace 关注过程，report 关注结果与关键指标。
        return {
            "run_id": task_state.run_id,
            "task_id": task_state.task_id,
            "status": task_state.status,
            "stop_reason": task_state.stop_reason,
            "final_answer": task_state.final_answer,
            "tool_steps": task_state.tool_steps,
            "attempts": task_state.attempts,
            "checkpoint_id": task_state.checkpoint_id,
            "resume_status": task_state.resume_status,
            "task_state": task_state.to_dict(),
            "prompt_metadata": prompt_metadata,
            "durable_promotions": list(self.last_durable_promotions),
            "durable_rejections": list(self.last_durable_rejections),
            "durable_superseded": list(self.last_durable_superseded),
            "redacted_env": self.detected_secret_env_summary(),
            "sandbox": self.sandbox_config.to_dict(),
        }

    def tool_example(self, name):
        return toolkit.tool_example(name)

    def validate_tool(self, name, args):
        """把通用工具校验和 runtime 级额外约束串起来。"""
        toolkit.validate_tool(self, name, args)
        if name == "delegate":
            if self.depth >= self.max_depth:
                raise ValueError("delegate depth exceeded")

    def tool_list_files(self, args):
        return toolkit.tool_list_files(self, args)

    def tool_read_file(self, args):
        return toolkit.tool_read_file(self, args)

    def tool_search(self, args):
        return toolkit.tool_search(self, args)

    def tool_run_shell(self, args):
        return toolkit.tool_run_shell(self, args)

    def tool_write_file(self, args):
        return toolkit.tool_write_file(self, args)

    def tool_patch_file(self, args):
        return toolkit.tool_patch_file(self, args)

    def tool_delegate(self, args):
        return toolkit.tool_delegate(self, args)

    def approve(self, name, args, reasons=None, force_prompt=False, enforce_read_only=True):
        if enforce_read_only and self.read_only:
            return False
        if self.approval_policy == "auto":
            if force_prompt:
                pass
            else:
                return True
        if self.approval_policy == "never":
            return False
        reason_text = ""
        clean_reasons = [str(reason) for reason in (reasons or []) if str(reason)]
        if clean_reasons:
            reason_text = " reasons=" + ",".join(dict.fromkeys(clean_reasons))
        try:
            answer = input(f"approve {name}{reason_text} {json.dumps(args, ensure_ascii=True)}? [y/N] ")
        except EOFError:
            return False
        return answer.strip().lower() in {"y", "yes"}

    @staticmethod
    def parse(raw):
        """把模型原始输出解析成 runtime 可执行的动作或最终答案。

        为什么存在：
        模型输出首先是自然语言文本，而 runtime 需要的是结构化决策：
        “这是工具调用”还是“这是最终答案”。如果没有这层解析，后面的工具校验、
        审批和执行链路就没法可靠工作。

        输入 / 输出：
        - 输入：模型返回的原始文本 `raw`
        - 输出：`(kind, payload)`，其中 `kind` 可能是 `tool`、`final`、`retry`

        在 agent 链路里的位置：
        它位于 `model_client.complete()` 之后、`run_tool()` 之前，是模型输出
        进入平台控制流的第一道结构化关口。
        """
        raw = str(raw)
        # 这里支持两种工具格式：
        # 1. <tool>...</tool> 里包 JSON，适合简短调用
        # 2. XML 风格属性/子标签，适合写文件这类多行内容
        if "<skills>" in raw and (
            ("<tool>" not in raw or raw.find("<skills>") < raw.find("<tool>"))
            and ("<final>" not in raw or raw.find("<skills>") < raw.find("<final>"))
        ):
            body = Pico.extract(raw, "skills")
            try:
                payload = json.loads(body)
            except Exception:
                return "skills_invalid", {"reason": "selection_parse_failed"}
            if not isinstance(payload, dict):
                return "skills_invalid", {"reason": "selection_schema_invalid"}
            return "skills", payload
        if "<tool>" in raw and ("<final>" not in raw or raw.find("<tool>") < raw.find("<final>")):
            body = Pico.extract(raw, "tool")
            try:
                payload = json.loads(body)
            except Exception:
                return "retry", Pico.retry_notice("model returned malformed tool JSON")
            if not isinstance(payload, dict):
                return "retry", Pico.retry_notice("tool payload must be a JSON object")
            if not str(payload.get("name", "")).strip():
                return "retry", Pico.retry_notice("tool payload is missing a tool name")
            args = payload.get("args", {})
            if args is None:
                payload["args"] = {}
            elif not isinstance(args, dict):
                return "retry", Pico.retry_notice()
            return "tool", payload
        if "<tool" in raw and ("<final>" not in raw or raw.find("<tool") < raw.find("<final>")):
            payload = Pico.parse_xml_tool(raw)
            if payload is not None:
                return "tool", payload
            return "retry", Pico.retry_notice()
        if "<final>" in raw:
            final = Pico.extract(raw, "final").strip()
            if final:
                return "final", final
            return "retry", Pico.retry_notice("model returned an empty <final> answer")
        raw = raw.strip()
        if raw:
            return "final", raw
        return "retry", Pico.retry_notice("model returned an empty response")

    @staticmethod
    def retry_notice(problem=None):
        prefix = "Runtime notice"
        if problem:
            prefix += f": {problem}"
        else:
            prefix += ": model returned malformed tool output"
        return (
            f"{prefix}. Reply with a valid <skills> selection, <tool> call, or a non-empty <final> answer. "
            'For multi-line files, prefer <tool name="write_file" path="file.py"><content>...</content></tool>.'
        )

    @staticmethod
    def parse_xml_tool(raw):
        match = re.search(r"<tool(?P<attrs>[^>]*)>(?P<body>.*?)</tool>", raw, re.S)
        if not match:
            return None
        attrs = Pico.parse_attrs(match.group("attrs"))
        name = str(attrs.pop("name", "")).strip()
        if not name:
            return None

        body = match.group("body")
        args = dict(attrs)
        for key in ("content", "old_text", "new_text", "command", "task", "pattern", "path"):
            if f"<{key}>" in body:
                args[key] = Pico.extract_raw(body, key)

        body_text = body.strip("\n")
        if name == "write_file" and "content" not in args and body_text:
            args["content"] = body_text
        if name == "delegate" and "task" not in args and body_text:
            args["task"] = body_text.strip()
        return {"name": name, "args": args}

    @staticmethod
    def parse_attrs(text):
        attrs = {}
        for match in re.finditer(r"""([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""", text):
            attrs[match.group(1)] = match.group(2) if match.group(2) is not None else match.group(3)
        return attrs

    @staticmethod
    def extract(text, tag):
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:].strip()
        return text[start:end].strip()

    @staticmethod
    def extract_raw(text, tag):
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        start = text.find(start_tag)
        if start == -1:
            return text
        start += len(start_tag)
        end = text.find(end_tag, start)
        if end == -1:
            return text[start:]
        return text[start:end]

    def reset(self):
        self.session["history"] = []
        self.session["memory"].clear()
        self.session["memory"].update(memorylib.default_memory_state())
        self.session["skill_runtime"] = skillslib.default_skill_runtime_state()
        self.active_skills = []
        self.available_skills_block = ""
        self.active_skills_block = ""
        self.last_skills_diagnostics = self.skills_diagnostics()
        self.memory = memorylib.LayeredMemory(self.session["memory"], workspace_root=self.root)
        self.session_store.save(self.session)

    def path(self, raw_path):
        path = Path(raw_path)
        path = path if path.is_absolute() else self.root / path
        resolved = path.resolve()
        # 所有文件类工具都被锚定在 workspace root 之下。
        # 这样既能防住 "../" 逃逸，也能防住符号链接解析后跳出仓库。
        if os.path.commonpath([str(self.root), str(resolved)]) != str(self.root):
            raise ValueError(f"path escapes workspace: {raw_path}")
        return resolved


MiniAgent = Pico

#!/usr/bin/env python3
"""Generate deterministic run artifacts that exercise Pico Skills V2."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pico.models import FakeModelClient  # noqa: E402
from pico.runtime import Pico, SessionStore  # noqa: E402
from pico.workspace import WorkspaceContext  # noqa: E402


OUTPUT_ROOT = ROOT / "artifacts" / "skills-debug-runs"


def build_workspace() -> Path:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "README.md").write_text("skills debug workspace\n", encoding="utf-8")
    return OUTPUT_ROOT


def run_scenarios(workspace_root: Path) -> dict:
    workspace = WorkspaceContext.build(ROOT)
    store = SessionStore(workspace_root / ".pico" / "sessions")

    scenarios = [
        {
            "name": "pytest_metrics_debug",
            "prompt": "Please debug the failing pytest workflow in tests/test_metrics.py.",
            "outputs": [
                '<skills>{"load_skills":["python_test_debug"],"reason":"Need the pytest debug workflow before reading the failing test file."}</skills>',
                '<tool>{"name":"read_file","args":{"path":"tests/test_metrics.py","start":240,"end":340}}</tool>',
                "<final>Reviewed the pytest target and prepared the next debugging step.</final>",
            ],
        },
        {
            "name": "pytest_pico_debug",
            "prompt": "Please debug the Python test regression in tests/test_pico.py.",
            "outputs": [
                '<skills>{"load_skills":["python_test_debug"],"reason":"Need the Python test debug workflow before inspecting the regression target."}</skills>',
                '<tool>{"name":"read_file","args":{"path":"tests/test_pico.py","start":120,"end":220}}</tool>',
                "<final>Inspected the regression target and narrowed the next verification step.</final>",
            ],
        },
        {
            "name": "pytest_runtime_debug",
            "prompt": "Please investigate the Python traceback path in pico/runtime.py.",
            "outputs": [
                '<skills>{"load_skills":["python_test_debug"],"reason":"Need the Python test debug workflow before reviewing the runtime path."}</skills>',
                '<tool>{"name":"read_file","args":{"path":"pico/runtime.py","start":1370,"end":1425}}</tool>',
                "<final>Read the runtime branch and captured the next debugging step.</final>",
            ],
        },
    ]

    summary = {"workspace_root": str(workspace_root), "runs_root": str(ROOT / ".pico" / "runs"), "scenarios": []}
    for scenario in scenarios:
        agent = Pico(
            model_client=FakeModelClient(scenario["outputs"]),
            workspace=workspace,
            session_store=store,
            approval_policy="auto",
            max_steps=4,
        )
        final_answer = agent.ask(scenario["prompt"])
        report_path = agent.run_store.report_path(agent.current_task_state)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summary["scenarios"].append(
            {
                "name": scenario["name"],
                "prompt": scenario["prompt"],
                "run_id": agent.current_task_state.run_id,
                "report_path": str(report_path),
                "final_answer": final_answer,
                "skills_diagnostics": report.get("prompt_metadata", {}).get("skills_diagnostics", {}),
            }
        )
    return summary


def main() -> int:
    workspace_root = build_workspace()
    summary = run_scenarios(workspace_root)
    output_path = workspace_root / "skills-debug-summary.json"
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

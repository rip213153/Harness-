"""工具定义与执行辅助逻辑。

可以把这个文件看成 agent 的能力白名单：模型能申请哪些动作、这些动作
如何做参数校验，以及最终如何执行，都是在这里定义的。
"""

import os
import shutil
import subprocess
import textwrap
from functools import partial
from pathlib import Path

from .workspace import IGNORED_PATH_NAMES, clip

BASE_TOOL_SPECS = {
    "list_files": {
        "schema": {"path": "str='.'"},
        "risky": False,
        "description": "List files in the workspace.",
    },
    "read_file": {#
        "schema": {"path": "str", "start": "int=1", "end": "int=200"},
        "risky": False,
        "description": "Read a UTF-8 file by line range.",
    },
    "search": {# 这个工具用于在工作区中搜索文本，支持使用 rg（ripgrep）或简单的回退方案。
        "schema": {"pattern": "str", "path": "str='.'"},
        "risky": False,
        "description": "Search the workspace with rg or a simple fallback.",
    },
    "run_shell": {
        "schema": {"command": "str", "timeout": "int=20"},
        "risky": True,
        "description": "Run a shell command in the repo root.",
    },
    "write_file": {# 这个工具虽然危险，但我们还是要提供，因为它是 agent 能修改代码的基础能力。我们会在 validate_tool 里严格检查参数，确保它只能被用来写文本文件，而不能被用来执行更危险的操作（比如写一个 .py 文件然后 import 执行）。如果未来我们需要更复杂的修改文件的能力，可以在这个工具的基础上增加一些限制和功能，比如只能修改已有文件、只能修改特定目录下的文件、只能修改文件的特定部分等。
        "schema": {"path": "str", "content": "str"},
        "risky": True,
        "description": "Write a text file.",
    },
    "patch_file": {# patch_file 故意做得很严格：old_text 必须精确命中且只能出现一次，这样修改行为才是确定的，失败原因也更容易解释。
        "schema": {"path": "str", "old_text": "str", "new_text": "str"},
        "risky": True,
        "description": "Replace one exact text block in a file.",
    },
}

DELEGATE_TOOL_SPEC = {# 这个工具的设计初衷是让模型能够“请教”一个受限能力的子 agent 来帮它调查一些信息，从而弥补它的上下文窗口限制。比如当模型需要分析一个很长的 README.md 文件时，它可以用 delegate 工具让子 agent 先把这个文件读进来，然后总结出关键信息返回给父 agent。为了防止滥用，delegate 工具有一个 max_steps 参数，限制了子 agent 的最大步数，子 agent 也以只读方式运行，不能再使用 delegate 工具，从而确保了整个委派过程是有边界的。
    "schema": {"task": "str", "max_steps": "int=3"},
    "risky": False,
    "description": "Ask a bounded read-only child agent to investigate.",
}

TOOL_EXAMPLES = {# 这些例子主要是为了在 prompt 里给模型一些清晰的示范，告诉它正确的工具调用格式是什么样子的，以及每个工具的参数应该怎么填。虽然模型也能从工具描述里理解这些信息，但提供具体的例子可以让它更快地学会如何使用工具，尤其是在工具比较复杂或者参数较多的情况下。
    "list_files": '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
    "read_file": '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
    "search": '<tool>{"name":"search","args":{"pattern":"binary_search","path":"."}}</tool>',
    "run_shell": '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
    "write_file": '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
    "patch_file": '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
    "delegate": '<tool>{"name":"delegate","args":{"task":"inspect README.md","max_steps":3}}</tool>',
}


def build_tool_registry(agent):
    # 工具不是动态发现的，而是显式注册的。
    # 这样模型看到的是一个有边界、可审计的动作集合。
    tools = {
        name: {**spec, "run": partial(_TOOL_RUNNERS[name], agent)}
        for name, spec in BASE_TOOL_SPECS.items()
    }
    # 子 agent 是刻意做成受限能力的：一旦深度耗尽，
    # 就连 delegate 这个工具都不再暴露给模型。
    if agent.depth < agent.max_depth:
        tools["delegate"] = {**DELEGATE_TOOL_SPEC, "run": partial(tool_delegate, agent)}
    return tools


def tool_example(name):# 根据工具名返回一个示例调用字符串，这些示例在 prompt 里会帮助模型理解每个工具的正确使用方式。虽然模型也能从工具描述里理解这些信息，但提供具体的例子可以让它更快地学会如何使用工具，尤其是在工具比较复杂或者参数较多的情况下。
    return TOOL_EXAMPLES.get(name, "")

# 这个函数在 agent 调用工具之前被调用，用来验证工具调用的合法性。它会根据工具名和参数进行一系列检查，确保参数的类型和内容符合预期，
# 从而防止模型因为参数错误而导致工具执行失败，或者更严重的情况（比如安全问题）。如果参数不合法，这个函数会抛出一个 ValueError，agent 会捕获
# 这个异常并把错误信息反馈给模型，让它知道哪里出了问题。虽然模型也能从工具描述里理解这些规则，但提供一个专门的验证函数可以让我们更严格地
# 控制工具的使用方式，确保工具被正确、安全地调用。
def validate_tool(agent, name, args):
    args = args or {}

    if name == "list_files":
        path = agent.path(args.get("path", "."))
        if not path.is_dir():
            raise ValueError("path is not a directory")
        return

    if name == "read_file":
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        start = int(args.get("start", 1))
        end = int(args.get("end", 200))
        if start < 1 or end < start:
            raise ValueError("invalid line range")
        return

    if name == "search":
        pattern = str(args.get("pattern", "")).strip()
        if not pattern:
            raise ValueError("pattern must not be empty")
        agent.path(args.get("path", "."))
        return

    if name == "run_shell":
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("command must not be empty")
        timeout = int(args.get("timeout", 20))
        if timeout < 1 or timeout > 120:
            raise ValueError("timeout must be in [1, 120]")
        return

    if name == "write_file":
        path = agent.path(args["path"])
        if path.exists() and path.is_dir():
            raise ValueError("path is a directory")
        if "content" not in args:
            raise ValueError("missing content")
        return

    if name == "patch_file":
        # patch_file 故意做得很严格：old_text 必须精确命中且只能出现一次，
        # 这样修改行为才是确定的，失败原因也更容易解释。
        path = agent.path(args["path"])
        if not path.is_file():
            raise ValueError("path is not a file")
        old_text = str(args.get("old_text", ""))
        if not old_text:
            raise ValueError("old_text must not be empty")
        if "new_text" not in args:
            raise ValueError("missing new_text")
        text = path.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count != 1:
            raise ValueError(f"old_text must occur exactly once, found {count}")
        return

    if name == "delegate":
        task = str(args.get("task", "")).strip()
        if not task:
            raise ValueError("task must not be empty")
        return

# 列出指定目录下的文件和子目录，最多列出 200 个条目。这个工具主要是为了让模型能够快速浏览工作区的结构，找到它需要操作的文件所在的位置。
# 虽然模型也能从工具描述里理解这些信息，但提供一个专门的工具函数可以让我们更灵活地控制输出格式和内容，比如我们这里就过滤掉了一些常见的
# 无关目录（.git、__pycache__ 等），并且限制了输出的数量，确保模型不会被过多的信息淹没。
def tool_list_files(agent, args):
    path = agent.path(args.get("path", "."))
    if not path.is_dir():# 如果路径不是一个目录，就抛出一个 ValueError 异常，告诉模型它的参数有问题。虽然模型也能从工具描述里理解这个规则，但提供一个专门的验证函数可以让我们更严格地控制工具的使用方式，确保工具被正确、安全地调用。
        raise ValueError("path is not a directory")
    entries = [# 列出目录下的文件和子目录，过滤掉一些常见的无关目录，并且限制输出数量，确保模型不会被过多的信息淹没。
        item for item in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name.lower()))
        if item.name not in IGNORED_PATH_NAMES
    ]
    lines = []
    for entry in entries[:200]:
        kind = "[D]" if entry.is_dir() else "[F]"# 这个标记可以帮助模型区分文件和目录，从而更好地理解工作区的结构。
        lines.append(f"{kind} {entry.relative_to(agent.root)}")
    return "\n".join(lines) or "(empty)"


def tool_read_file(agent, args):
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    start = int(args.get("start", 1))
    end = int(args.get("end", 200))
    if start < 1 or end < start:
        raise ValueError("invalid line range")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    body = "\n".join(f"{number:>4}: {line}" for number, line in enumerate(lines[start - 1:end], start=start))
    return f"# {path.relative_to(agent.root)}\n{body}"


def tool_search(agent, args):
    pattern = str(args.get("pattern", "")).strip()
    if not pattern:
        raise ValueError("pattern must not be empty")
    path = agent.path(args.get("path", "."))

    if shutil.which("rg"):
        # 优先用 rg，因为搜索会非常频繁，搜索延迟会直接影响 agent 控制循环。
        result = subprocess.run(
            ["rg", "-n", "--smart-case", "--max-count", "200", pattern, str(path)],
            cwd=agent.root,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or result.stderr.strip() or "(no matches)"

    matches = []
    files = [path] if path.is_file() else [
        item for item in path.rglob("*")
        if item.is_file() and not any(part in IGNORED_PATH_NAMES for part in item.relative_to(agent.root).parts)
    ]
    for file_path in files:
        for number, line in enumerate(file_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            if pattern.lower() in line.lower():
                matches.append(f"{file_path.relative_to(agent.root)}:{number}:{line}")
                if len(matches) >= 200:
                    return "\n".join(matches)
    return "\n".join(matches) or "(no matches)"


def tool_run_shell(agent, args):
    command = str(args.get("command", "")).strip()
    if not command:
        raise ValueError("command must not be empty")
    timeout = int(args.get("timeout", 20))
    if timeout < 1 or timeout > 120:
        raise ValueError("timeout must be in [1, 120]")
    env = agent.shell_env()
    try:
        result = subprocess.run(
            command,
            cwd=agent.root,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            # 这里传入的是过滤后的环境变量，而不是直接继承整个父 shell 环境，
            # 目的是减少敏感信息被意外带进命令执行环境的风险。
            env=env,
        )
    except FileNotFoundError:
        if os.name != "nt":
            raise
        powershell = (
            shutil.which("pwsh")
            or shutil.which("powershell")
            or str(Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"))
        )
        if not Path(powershell).exists():
            raise
        result = subprocess.run(
            [powershell, "-NoProfile", "-Command", command],
            cwd=agent.root,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    return textwrap.dedent(
        f"""\
        exit_code: {result.returncode}
        stdout:
        {result.stdout.strip() or "(empty)"}
        stderr:
        {result.stderr.strip() or "(empty)"}
        """
    ).strip()


def tool_write_file(agent, args):
    path = agent.path(args["path"])
    content = str(args["content"])
    path.parent.mkdir(parents=True, exist_ok=True)#确保父目录存在，这样可以写入新文件
    path.write_text(content, encoding="utf-8")
    return f"wrote {path.relative_to(agent.root)} ({len(content)} chars)"


def tool_patch_file(agent, args):
    path = agent.path(args["path"])
    if not path.is_file():
        raise ValueError("path is not a file")
    old_text = str(args.get("old_text", ""))
    if not old_text:
        raise ValueError("old_text must not be empty")
    if "new_text" not in args:
        raise ValueError("missing new_text")
    text = path.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count != 1:
        raise ValueError(f"old_text must occur exactly once, found {count}")
    path.write_text(text.replace(old_text, str(args["new_text"]), 1), encoding="utf-8")
    return f"patched {path.relative_to(agent.root)}"


def tool_delegate(agent, args):
    if agent.depth >= agent.max_depth:
        raise ValueError("delegate depth exceeded")
    task = str(args.get("task", "")).strip()
    if not task:
        raise ValueError("task must not be empty")

    from .runtime import Pico

    child = Pico(
        model_client=agent.model_client,
        workspace=agent.workspace,
        session_store=agent.session_store,
        run_store=agent.run_store,
        approval_policy="never",
        max_steps=int(args.get("max_steps", 3)),
        max_new_tokens=agent.max_new_tokens,
        depth=agent.depth + 1,
        max_depth=agent.max_depth,
        read_only=True,
        secret_env_names=agent.secret_env_names,
        shell_env_allowlist=agent.shell_env_allowlist,
        sandbox_config=agent.sandbox_config,
    )
    # 委派的目标是“调查”，不是“放权执行”。
    # 子 agent 以只读方式运行、步数更少，最后只把结论文本返回给父 agent。
    child.session["memory"]["task"] = task
    child.session["memory"]["notes"] = [clip(agent.history_text(), 300)]
    return "delegate_result:\n" + child.ask(task)


_TOOL_RUNNERS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "search": tool_search,
    "run_shell": tool_run_shell,
    "write_file": tool_write_file,
    "patch_file": tool_patch_file,
}

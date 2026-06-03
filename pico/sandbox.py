"""Operation-time sandbox policy helpers.

This module does not execute commands and does not prompt the user. It only
classifies shell intent so runtime can make one approval decision per tool call.
"""

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path


SANDBOX_ACTION_ALLOW = "allow"
SANDBOX_ACTION_ASK = "ask"
SANDBOX_ACTION_DENY = "deny"

SANDBOX_MODE_AUTO = "auto"
SANDBOX_MODE_GUARDED = "guarded"
SANDBOX_MODE_OFF = "off"
SANDBOX_MODE_UNAVAILABLE = "unavailable"

NETWORK_ALLOW = "allow"
NETWORK_ASK = "ask"
NETWORK_DENY = "deny"

REASON_NETWORK_ACCESS = "network_access"
REASON_READ_ONLY_WRITE = "read_only_write"
REASON_UNKNOWN_SHELL_RISK = "unknown_shell_risk"
REASON_SANDBOX_OFF = "sandbox_off"
REASON_GUARDED_POLICY = "guarded_policy"
REASON_SANDBOX_UNAVAILABLE = "sandbox_unavailable"
REASON_BARE_GIT_STRUCTURE = "bare_git_structure"

_CONTROL_PATTERN = re.compile(r"(&&|\|\||;|\||`|\$\(|\n)")
_REDIRECT_WRITE_PATTERN = re.compile(r"(?<![<])(?:^|[^<])(?:\d?>{1,2}|\*>)")

_NETWORK_COMMANDS = {
    "curl",
    "wget",
    "invoke-webrequest",
    "invoke-restmethod",
}
_INSTALL_COMMANDS = {
    ("npm", "install"),
    ("npm", "i"),
    ("pip", "install"),
    ("pip3", "install"),
    ("uv", "add"),
    ("uv", "pip"),
    ("cargo", "install"),
}
_WRITE_COMMANDS = {
    "rm",
    "del",
    "erase",
    "move",
    "mv",
    "copy",
    "cp",
    "mkdir",
    "rmdir",
    "touch",
    "new-item",
    "remove-item",
    "move-item",
    "copy-item",
    "set-content",
    "add-content",
    "out-file",
    "tee-object",
}
_GIT_NETWORK_SUBCOMMANDS = {"clone", "fetch", "pull", "push"}
_GIT_WRITE_SUBCOMMANDS = {
    "commit",
    "checkout",
    "switch",
    "reset",
    "clean",
    "merge",
    "rebase",
    "apply",
}


@dataclass(frozen=True)
class SandboxConfig:
    mode: str = SANDBOX_MODE_AUTO
    network: str = NETWORK_ASK
    fail_if_unavailable: bool = False
    enabled: bool = True

    @classmethod
    def from_values(cls, mode=None, network=None, fail_if_unavailable=False):
        normalized_mode = (mode or SANDBOX_MODE_AUTO).strip().lower()
        normalized_network = (network or NETWORK_ASK).strip().lower()
        if normalized_mode not in {SANDBOX_MODE_AUTO, SANDBOX_MODE_GUARDED, SANDBOX_MODE_OFF}:
            raise ValueError(f"invalid sandbox mode: {mode}")
        if normalized_network not in {NETWORK_ALLOW, NETWORK_ASK, NETWORK_DENY}:
            raise ValueError(f"invalid sandbox network policy: {network}")
        return cls(
            mode=normalized_mode,
            network=normalized_network,
            fail_if_unavailable=bool(fail_if_unavailable),
            enabled=normalized_mode != SANDBOX_MODE_OFF,
        )

    def to_dict(self):
        return {
            "mode": self.mode,
            "network": self.network,
            "fail_if_unavailable": bool(self.fail_if_unavailable),
            "enabled": bool(self.enabled),
        }


@dataclass
class SandboxDecision:
    action: str
    mode: str
    backend: str = "policy"
    reasons: list[str] = field(default_factory=list)
    network_decision: str = ""

    def to_metadata(self):
        return {
            "sandbox_enabled": self.mode != SANDBOX_MODE_OFF,
            "sandbox_mode": self.mode,
            "sandbox_backend": self.backend,
            "sandbox_decision": self.action,
            "sandbox_reasons": list(dict.fromkeys(self.reasons)),
            "network_decision": self.network_decision,
        }


def normalize_config(config=None):
    if config is None:
        return SandboxConfig()
    if isinstance(config, SandboxConfig):
        return config
    if isinstance(config, dict):
        return SandboxConfig.from_values(
            mode=config.get("mode", SANDBOX_MODE_AUTO),
            network=config.get("network", NETWORK_ASK),
            fail_if_unavailable=config.get("fail_if_unavailable", False),
        )
    raise TypeError("sandbox_config must be SandboxConfig, dict, or None")


def evaluate_shell(command, *, read_only=False, config=None, repo_root=None, platform=None):
    config = normalize_config(config)
    if not config.enabled or config.mode == SANDBOX_MODE_OFF:
        return SandboxDecision(
            action=SANDBOX_ACTION_ALLOW,
            mode=SANDBOX_MODE_OFF,
            backend="none",
            reasons=[REASON_SANDBOX_OFF],
            network_decision=config.network,
        )

    mode = SANDBOX_MODE_GUARDED
    backend = "policy"
    reasons = [REASON_GUARDED_POLICY]
    risks = classify_shell(command)
    reasons.extend(risks)

    if repo_root and has_bare_git_structure(repo_root):
        reasons.append(REASON_BARE_GIT_STRUCTURE)

    if config.fail_if_unavailable and config.mode == "os":
        return SandboxDecision(
            action=SANDBOX_ACTION_DENY,
            mode=SANDBOX_MODE_UNAVAILABLE,
            backend="unavailable",
            reasons=[REASON_SANDBOX_UNAVAILABLE],
            network_decision=config.network,
        )

    if read_only and REASON_READ_ONLY_WRITE in risks:
        return SandboxDecision(
            action=SANDBOX_ACTION_DENY,
            mode=mode,
            backend=backend,
            reasons=reasons,
            network_decision=config.network,
        )

    if REASON_NETWORK_ACCESS in risks:
        if config.network == NETWORK_DENY:
            return SandboxDecision(
                action=SANDBOX_ACTION_DENY,
                mode=mode,
                backend=backend,
                reasons=reasons,
                network_decision=NETWORK_DENY,
            )
        if config.network == NETWORK_ASK:
            return SandboxDecision(
                action=SANDBOX_ACTION_ASK,
                mode=mode,
                backend=backend,
                reasons=reasons,
                network_decision=NETWORK_ASK,
            )

    if REASON_UNKNOWN_SHELL_RISK in risks or REASON_BARE_GIT_STRUCTURE in reasons:
        return SandboxDecision(
            action=SANDBOX_ACTION_ASK,
            mode=mode,
            backend=backend,
            reasons=reasons,
            network_decision=config.network,
        )

    return SandboxDecision(
        action=SANDBOX_ACTION_ALLOW,
        mode=mode,
        backend=backend,
        reasons=reasons,
        network_decision=config.network,
    )


def classify_shell(command):
    command = str(command or "")
    lower = command.lower()
    reasons = []
    if _REDIRECT_WRITE_PATTERN.search(command):
        reasons.append(REASON_READ_ONLY_WRITE)
    if _CONTROL_PATTERN.search(command):
        reasons.append(REASON_UNKNOWN_SHELL_RISK)

    tokens = _split_tokens(command)
    if tokens:
        first = _command_name(tokens[0])
        second = _command_name(tokens[1]) if len(tokens) > 1 else ""
        if first in _WRITE_COMMANDS:
            reasons.append(REASON_READ_ONLY_WRITE)
        if first in _NETWORK_COMMANDS:
            reasons.append(REASON_NETWORK_ACCESS)
        if (first, second) in _INSTALL_COMMANDS:
            reasons.append(REASON_NETWORK_ACCESS)
            reasons.append(REASON_READ_ONLY_WRITE)
        if first == "git":
            if second in _GIT_NETWORK_SUBCOMMANDS:
                reasons.append(REASON_NETWORK_ACCESS)
                if second in {"clone", "pull"}:
                    reasons.append(REASON_READ_ONLY_WRITE)
            if second in _GIT_WRITE_SUBCOMMANDS:
                reasons.append(REASON_READ_ONLY_WRITE)

    # PowerShell redirection aliases can be embedded in otherwise simple input.
    for name in _WRITE_COMMANDS:
        if re.search(rf"(?i)(^|[\s|;&]){re.escape(name)}($|[\s])", lower):
            reasons.append(REASON_READ_ONLY_WRITE)
            break

    return list(dict.fromkeys(reasons))


def has_bare_git_structure(repo_root):
    root = Path(repo_root)
    try:
        git_dir = root / ".git"
        suspicious = [root / "HEAD", root / "objects", root / "refs", root / "config"]
        if git_dir.exists():
            return False
        return all(path.exists() for path in suspicious[:3]) and suspicious[3].exists()
    except OSError:
        return False


def _split_tokens(command):
    try:
        if os.name == "nt":
            return shlex.split(command, posix=False)
        return shlex.split(command)
    except ValueError:
        return []


def _command_name(token):
    token = str(token or "").strip().strip("\"'")
    name = Path(token).name.lower()
    for suffix in (".exe", ".cmd", ".bat", ".ps1"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name

"""One-shot restart support after installing GPU runtime components."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass

RESTART_FLAG = "--restart-after-gpu-download"
WAIT_PID_FLAG = "--wait-for-pid"
WAIT_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class RestartCommand:
    program: str
    args: list[str]
    cwd: str


def _strip_restart_args(argv: Sequence[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == RESTART_FLAG:
            i += 1
            if i < len(argv) and argv[i] == WAIT_PID_FLAG:
                i += 1
                if i < len(argv) and argv[i].isdigit():
                    i += 1
            elif i < len(argv) and (
                    argv[i].startswith(WAIT_PID_FLAG + "=") or argv[i].isdigit()):
                i += 1
            continue
        if arg == WAIT_PID_FLAG:
            i += 2
            continue
        if arg.startswith(WAIT_PID_FLAG + "="):
            i += 1
            continue
        out.append(arg)
        i += 1
    return out


def parse_restart_args(argv: Sequence[str]) -> tuple[bool, int | None, list[str]]:
    """Return (restart_requested, old_pid, remaining_original_args)."""
    args = list(argv)
    requested = RESTART_FLAG in args
    old_pid: int | None = None
    for i, arg in enumerate(args):
        if arg == RESTART_FLAG:
            if (i + 2 < len(args) and args[i + 1] == WAIT_PID_FLAG
                    and args[i + 2].isdigit()):
                old_pid = int(args[i + 2])
            elif i + 1 < len(args) and args[i + 1].startswith(WAIT_PID_FLAG + "="):
                value = args[i + 1].split("=", 1)[1]
                old_pid = int(value) if value.isdigit() else None
            elif i + 1 < len(args) and args[i + 1].isdigit():
                old_pid = int(args[i + 1])
            break
    for i, arg in enumerate(args):
        if arg == WAIT_PID_FLAG and i + 1 < len(args) and args[i + 1].isdigit():
            old_pid = int(args[i + 1])
            break
        if arg.startswith(WAIT_PID_FLAG + "="):
            value = arg.split("=", 1)[1]
            if value.isdigit():
                old_pid = int(value)
            break
    return requested, old_pid, _strip_restart_args(args)


def is_restart_launch(argv: Sequence[str] | None = None) -> bool:
    args = sys.argv[1:] if argv is None else argv
    return RESTART_FLAG in args


def build_restart_command(
    executable: str,
    argv: Sequence[str],
    *,
    frozen: bool,
    old_pid: int,
    cwd: str | None = None,
) -> RestartCommand:
    """Build a direct, shell-free restart command for this application."""
    if not isinstance(old_pid, int) or old_pid <= 0:
        raise ValueError(f"invalid old pid: {old_pid!r}")
    program = os.path.abspath(executable)
    if not os.path.isabs(program):
        raise ValueError(f"restart executable must be absolute: {program!r}")
    if frozen:
        original = list(argv[1:]) if argv else []
        args = [RESTART_FLAG, WAIT_PID_FLAG, str(old_pid)] + _strip_restart_args(original)
    else:
        if not argv:
            raise ValueError("source launch requires the script path in argv[0]")
        script = os.path.abspath(argv[0])
        if not script.lower().endswith(".py"):
            raise ValueError(f"source launch target must be the app script: {script!r}")
        args = [script, RESTART_FLAG, WAIT_PID_FLAG, str(old_pid)] + _strip_restart_args(list(argv[1:]))
    return RestartCommand(program=program, args=args, cwd=cwd or os.getcwd())


def launch_restart(
    *,
    executable: str | None = None,
    argv: Sequence[str] | None = None,
    frozen: bool | None = None,
    old_pid: int | None = None,
    cwd: str | None = None,
) -> tuple[int | None, str]:
    """Start the restarted application directly and return (child_pid, result)."""
    if executable is None:
        executable = sys.executable
    if argv is None:
        argv = sys.argv
    if frozen is None:
        frozen = bool(getattr(sys, "frozen", False))
    if old_pid is None:
        old_pid = os.getpid()
    try:
        command = build_restart_command(
            executable, argv, frozen=bool(frozen), old_pid=old_pid, cwd=cwd)
        proc = subprocess.Popen(
            [command.program, *command.args], cwd=command.cwd,
            shell=False, close_fds=True)
        return proc.pid, f"started pid={proc.pid}"
    except (OSError, ValueError) as exc:
        return None, f"failed: {exc!r}"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        import ctypes
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        WAIT_TIMEOUT = 0x00000102
        handle = ctypes.windll.kernel32.OpenProcess(
            SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            return ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_for_pid_exit(pid: int, timeout_s: float = WAIT_TIMEOUT_S,
                      poll_s: float = 0.1) -> bool:
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        if not _pid_alive(pid):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(poll_s, remaining))

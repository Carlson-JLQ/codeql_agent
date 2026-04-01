from __future__ import annotations

import contextlib
import io
import multiprocessing
import traceback
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class SandboxResult:
    success: bool
    stdout: str
    stderr: str
    globals_dump: dict[str, str]


def _run_code(code: str, allowed_root: str, queue: multiprocessing.Queue) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    safe_builtins = {
        "len": len,
        "min": min,
        "max": max,
        "sum": sum,
        "sorted": sorted,
        "enumerate": enumerate,
        "range": range,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "print": print,
    }
    global_env = {
        "__builtins__": safe_builtins,
        "Path": Path,
        "ALLOWED_ROOT": Path(allowed_root),
    }
    local_env: dict[str, object] = {}
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(code, global_env, local_env)
        queue.put(
            SandboxResult(
                success=True,
                stdout=stdout.getvalue(),
                stderr=stderr.getvalue(),
                globals_dump={key: repr(value)[:200] for key, value in local_env.items()},
            )
        )
    except Exception:
        queue.put(
            SandboxResult(
                success=False,
                stdout=stdout.getvalue(),
                stderr=stderr.getvalue() + traceback.format_exc(),
                globals_dump={},
            )
        )


class PythonToolSandbox:
    """Small research-prototype sandbox for read-only Python analysis snippets."""

    def __init__(self, allowed_root: str | Path, timeout_seconds: int = 5) -> None:
        self.allowed_root = Path(allowed_root)
        self.timeout_seconds = timeout_seconds

    def run(self, code: str) -> SandboxResult:
        queue: multiprocessing.Queue = multiprocessing.Queue()
        process = multiprocessing.Process(target=_run_code, args=(code, str(self.allowed_root), queue))
        process.start()
        process.join(timeout=self.timeout_seconds)
        if process.is_alive():
            process.terminate()
            process.join()
            return SandboxResult(
                success=False,
                stdout="",
                stderr="Sandbox timed out.",
                globals_dump={},
            )
        if queue.empty():
            return SandboxResult(
                success=False,
                stdout="",
                stderr="Sandbox terminated without output.",
                globals_dump={},
            )
        return queue.get()

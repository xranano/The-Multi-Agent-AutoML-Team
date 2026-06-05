from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


BLOCKED_PATTERNS = [
    r"\bsubprocess\b",
    r"\bos\.system\b",
    r"\bos\.popen\b",
    r"\bos\.remove\b",
    r"\bos\.unlink\b",
    r"\bshutil\.rmtree\b",
    r"\bPath\([^)]*\)\.unlink\b",
    r"\bopen\([^)]*[\"']w",
    r"\brequests\b",
    r"\bsocket\b",
    r"\burllib\b",
    r"\bhttpx\b",
    r"\bpickle\b",
    r"\bmarshal\b",
    r"\b__import__\b",
    r"\beval\(",
    r"\bexec\(",
]


def validate_code(code: str) -> None:
    """Lightweight best-effort guard against obviously dangerous code.

    This is NOT a real sandbox: the generated script still runs as a normal
    subprocess with the same user, environment, and filesystem access. The
    regex blocklist only catches the most common foot-guns and is trivially
    bypassable. Only run this against models/inputs you trust.
    """
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, code):
            raise ValueError(f"Generated code contains blocked pattern: {pattern}")


def execute_python_code(code: str, outputs_dir: str, attempt: int, timeout: int = 90) -> dict[str, Any]:
    validate_code(code)
    outputs = Path(outputs_dir)
    runtime = outputs / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    attempt_path = outputs / f"generated_training_attempt_{attempt}.py"
    attempt_path.write_text(code, encoding="utf-8")

    runtime_script = runtime / attempt_path.name
    shutil.copyfile(attempt_path, runtime_script)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        [sys.executable, str(runtime_script.resolve())],
        cwd=str(runtime),
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    return {
        "attempt": attempt,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "script": str(attempt_path),
    }

"""Small helpers shared by the pipeline stages."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with one consistent format.

    Args:
        name: Usually ``__name__``.

    Returns:
        A configured logger.
    """
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    for noisy in ("great_expectations", "mlflow", "alembic", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger(name)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Compute the SHA-256 digest of a file without loading it whole.

    Args:
        path: File to hash.
        chunk: Read size in bytes.

    Returns:
        The hex digest.
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> Path:
    """Write JSON with stable formatting, creating parent folders.

    Args:
        path: Destination file.
        payload: JSON-serialisable object. Timestamps are written as ISO strings.

    Returns:
        The path written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, default=str, sort_keys=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    """Read a JSON file written by :func:`write_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git_commit(root: Path) -> str:
    """Return the current git commit, or ``"unknown"`` outside a repository."""
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"

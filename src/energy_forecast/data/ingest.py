"""Download the industrial energy star schema from its pinned Hugging Face revision.

Each file is checked against the SHA-256 recorded in ``params.yaml``; a file that
is already present with the right digest is not downloaded again.
"""

from __future__ import annotations

from pathlib import Path

import httpx

from energy_forecast.config import DataConfig
from energy_forecast.utils import get_logger, sha256_file

log = get_logger(__name__)
HF_URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}"


class ChecksumError(RuntimeError):
    """A downloaded or cached file does not match its expected digest."""


def file_url(cfg: DataConfig, file: str) -> str:
    """Build the download URL of one dataset file at the pinned revision.

    Args:
        cfg: Data settings with the repository and revision.
        file: Path inside the dataset repository.

    Returns:
        The HTTPS URL.
    """
    return HF_URL.format(repo=cfg.repo, revision=cfg.revision, file=file)


def download_file(url: str, dest: Path, expected_sha: str, client: httpx.Client) -> Path:
    """Stream one file to disk and verify its digest before keeping it.

    Args:
        url: Source URL.
        dest: Final location; written through a ``.part`` file.
        expected_sha: SHA-256 the file must have.
        client: HTTP client (injected so tests can mock the network).

    Returns:
        The destination path.

    Raises:
        ChecksumError: The downloaded bytes have another digest.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)
    got = sha256_file(tmp)
    if got != expected_sha:
        tmp.unlink(missing_ok=True)
        raise ChecksumError(f"{dest.name}: expected sha256 {expected_sha}, got {got}")
    tmp.replace(dest)
    return dest


def ingest(
    cfg: DataConfig, raw_dir: Path, client: httpx.Client | None = None, force: bool = False
) -> dict[str, str]:
    """Make sure every raw file is present and intact.

    Args:
        cfg: Data settings (repository, revision, files and digests).
        raw_dir: Absolute folder that receives the files.
        client: Optional HTTP client; one with a 5-minute timeout is created if omitted.
        force: Download even if a valid copy exists.

    Returns:
        Mapping of file path to the status ``"cached"`` or ``"downloaded"``.
    """
    status: dict[str, str] = {}
    own = client is None
    client = client or httpx.Client(timeout=300)
    try:
        for file, sha in cfg.files.items():
            dest = raw_dir / file
            if not force and dest.exists() and sha256_file(dest) == sha:
                status[file] = "cached"
                continue
            log.info("downloading %s", file)
            download_file(file_url(cfg, file), dest, sha, client)
            status[file] = "downloaded"
    finally:
        if own:
            client.close()
    return status

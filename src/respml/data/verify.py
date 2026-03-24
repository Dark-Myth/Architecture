from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from respml.core.interfaces import DatasetVerifier


class Sha256DatasetVerifier(DatasetVerifier):
    """Verifies required files and optional SHA-256 checksums."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        del params

    def verify(
        self,
        target_dir: str,
        required_files: list[str] | None = None,
        expected_hashes: Mapping[str, str] | None = None,
    ) -> Mapping[str, Any]:
        root = Path(target_dir)
        required = required_files or []
        hashes = dict(expected_hashes or {})

        missing_files: list[str] = []
        for rel_path in required:
            if not (root / rel_path).exists():
                missing_files.append(rel_path)

        hash_mismatches: dict[str, dict[str, str]] = {}
        for rel_path, expected in hashes.items():
            file_path = root / rel_path
            if not file_path.exists():
                missing_files.append(rel_path)
                continue
            actual = _sha256_file(file_path)
            if actual.lower() != expected.lower():
                hash_mismatches[rel_path] = {"expected": expected, "actual": actual}

        unique_missing = sorted(set(missing_files))
        return {
            "ok": not unique_missing and not hash_mismatches,
            "missing_files": unique_missing,
            "hash_mismatches": hash_mismatches,
        }


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()

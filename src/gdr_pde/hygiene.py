"""Release hygiene checks for the anonymous source artifact."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, Sequence

MAX_FILE_BYTES = 5 * 1024 * 1024
FORBIDDEN_SUFFIXES = {
    ".ckpt",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
}
EXCLUDED_PARTS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
}
PRIVATE_PATHS = tuple(
    re.compile(re.escape(prefix))
    for prefix in (
        "/" + "opt/data/private/",
        "/" + "root/",
        "/" + "home/",
    )
)
CREDENTIAL = re.compile(
    r"(?i)\b(?:api[_-]?key|access[_-]?token|password|secret)\b"
    r"\s*[:=]\s*[\"']?[A-Za-z0-9_./+=-]{8,}"
)
PRIVATE_KEY = re.compile("BEGIN " + "(?:RSA |OPENSSH |EC )?PRIVATE KEY")
EMAIL = re.compile(
    r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b"
)


@dataclass(frozen=True)
class Finding:
    """One release-hygiene violation."""

    path: str
    rule: str
    detail: str


def _excluded(relative: Path) -> bool:
    parts = relative.parts
    if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") for part in parts):
        return True
    return len(parts) >= 2 and parts[0:2] == ("docs", "superpowers")


def release_files(root: str | Path) -> list[Path]:
    """Return sorted public files, excluding generated and internal content."""

    base = Path(root)
    return [
        path
        for path in sorted(base.rglob("*"))
        if path.is_file() and not _excluded(path.relative_to(base))
    ]


def _text_findings(relative: Path, text: str) -> Iterable[Finding]:
    rendered = relative.as_posix()
    if any(pattern.search(text) for pattern in PRIVATE_PATHS):
        yield Finding(rendered, "private-path", "private absolute path")
    if CREDENTIAL.search(text) or PRIVATE_KEY.search(text):
        yield Finding(rendered, "credential", "credential-like content")
    for match in EMAIL.finditer(text):
        if not match.group(0).lower().endswith("@example.invalid"):
            yield Finding(rendered, "email", "non-anonymous email address")
            break


def scan_tree(root: str | Path) -> list[Finding]:
    """Scan the public file set for private, generated, or oversized content."""

    base = Path(root)
    findings: list[Finding] = []
    for path in release_files(base):
        relative = path.relative_to(base)
        rendered = relative.as_posix()
        if path.is_symlink():
            findings.append(Finding(rendered, "symlink", "symlinks are excluded"))
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append(
                Finding(rendered, "forbidden-file", "data or checkpoint file")
            )
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            findings.append(Finding(rendered, "large-file", f"{size} bytes"))
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            findings.append(Finding(rendered, "binary-file", "not UTF-8 text"))
            continue
        findings.extend(_text_findings(relative, text))
    return findings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check an anonymous GDR source tree before submission.",
    )
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    findings = scan_tree(arguments.root)
    if findings:
        for finding in findings:
            print(f"{finding.rule}: {finding.path}: {finding.detail}")
        raise SystemExit(1)
    print("release hygiene: clean")


if __name__ == "__main__":
    main()

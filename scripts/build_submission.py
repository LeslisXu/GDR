#!/usr/bin/env python3
"""Build a deterministic anonymous source archive."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import tarfile
from typing import Sequence

from gdr_pde.hygiene import release_files, scan_tree


def build_archive(
    root: str | Path,
    output: str | Path,
    *,
    archive_root: str = "AAAI27_GDR_code",
) -> Path:
    """Validate and archive the public file set with normalized metadata."""

    base = Path(root).resolve()
    destination = Path(output).resolve()
    findings = scan_tree(base)
    if findings:
        summary = "; ".join(
            f"{finding.rule}:{finding.path}" for finding in findings
        )
        raise ValueError(f"release hygiene failed: {summary}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [path for path in release_files(base) if path.resolve() != destination]
    with destination.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w") as archive:
                for path in files:
                    relative = path.relative_to(base)
                    info = tarfile.TarInfo(f"{archive_root}/{relative.as_posix()}")
                    info.size = path.stat().st_size
                    info.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    with path.open("rb") as handle:
                        archive.addfile(info, handle)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the deterministic AAAI-27 GDR source archive.",
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dist/AAAI27_GDR_code.tar.gz"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    try:
        output = build_archive(arguments.root, arguments.output)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    print(output)


if __name__ == "__main__":
    main()

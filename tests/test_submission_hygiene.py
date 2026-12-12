import tarfile
from pathlib import Path

from gdr_pde.hygiene import scan_tree
from scripts.build_submission import build_archive


def test_artifact_tree_has_no_hygiene_findings():
    assert scan_tree(Path(".")) == []


def test_scanner_detects_sensitive_content_and_forbidden_files(tmp_path: Path):
    private_path = "/" + "root/private/run"
    credential = "api" + "_key = abcdefghijklmnop"
    (tmp_path / "notes.txt").write_text(
        f"{private_path}\n{credential}\n",
        encoding="utf-8",
    )
    (tmp_path / "weights.ckpt").write_bytes(b"checkpoint")

    findings = scan_tree(tmp_path)
    rules = {finding.rule for finding in findings}

    assert "private-path" in rules
    assert "credential" in rules
    assert "forbidden-file" in rules


def test_submission_archive_is_deterministic_and_excludes_internal_files(
    tmp_path: Path,
):
    first = tmp_path / "first.tar.gz"
    second = tmp_path / "second.tar.gz"

    build_archive(Path("."), first)
    build_archive(Path("."), second)

    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:gz") as archive:
        names = archive.getnames()

    assert "AAAI27_GDR_code/README.md" in names
    assert not any("/.git/" in f"/{name}/" for name in names)
    assert not any("/docs/superpowers/" in f"/{name}/" for name in names)
    assert not any(Path(name).suffix in {".pt", ".pth", ".ckpt"} for name in names)

"""Create a reviewable repository inventory; source sharing is opt-in.

Run: python -m project.tools.bundle_repo
Add individual approved files: --include INSTALL.md --include .gitignore
Only tracked, allowlisted text files can be included. Review before uploading.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
INVENTORY_DIRS = {"project", "meeting", "tests", "docs", "docker", ".devcontainer"}
ROOT_TEXT = {
    "README.txt", "INSTALL.md", "AGENTS.md", "CLAUDE.md",
    "Dockerfile", "docker-compose.yml", "requirements.txt",
    "pyproject.toml", ".gitignore", ".dockerignore", ".gitattributes",
}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".json", ".yaml", ".yml", ".sh", ".ps1", ".lock"}
BLOCKED_PARTS = {".git", "_external", "artifacts", "__pycache__", "_chatgpt_bundle", ".ssh", ".aws", ".azure", ".streamlit", "secrets", "credentials"}
PRIVATE_BASENAMES = {"readme.md", "license"}
BLOCKED_SUFFIXES = {".pem", ".key", ".pfx", ".p12", ".env"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def tracked_paths() -> list[str]:
    return sorted(set(git("ls-files", "-z").decode("utf-8", errors="surrogateescape").split("\0")) - {""})


def privately_excluded(name: str) -> bool:
    return PurePosixPath(name).name.lower() in PRIVATE_BASENAMES


def allowed(name: str) -> bool:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or privately_excluded(name):
        return False
    for part in p.parts:
        lower = part.lower()
        if (lower in BLOCKED_PARTS or lower.startswith(".env")
                or "secret" in lower or "credential" in lower
                or PurePosixPath(lower).suffix in BLOCKED_SUFFIXES):
            return False
    return name in ROOT_TEXT or (
        p.parts[0] in INVENTORY_DIRS and p.suffix.lower() in TEXT_SUFFIXES
    )


def local_file(name: str) -> Path:
    path = ROOT / name
    # Never follow symlinks, including intermediate directory symlinks.
    if any((ROOT / Path(*PurePosixPath(name).parts[:i])).is_symlink()
           for i in range(1, len(PurePosixPath(name).parts) + 1)):
        raise ValueError(f"Symlink excluded: {name}")
    if not path.is_file() or not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"Missing or unsafe file: {name}")
    return path


def inventory(paths: list[str]) -> str:
    paths = [name for name in paths if not privately_excluded(name)]
    counts = Counter(PurePosixPath(p).parts[0] for p in paths)
    rows = [
        "REPOSITORY REVIEW — METADATA ONLY", "",
        "Index: tracked paths; sizes and line counts: current working tree.",
        "Untracked files, Git history and explicitly excluded filenames are not included.",
        "Review filenames and metadata before sharing.", "",
        f"HEAD: {git('rev-parse', 'HEAD').decode().strip()}",
        f"Tracked file count (after filename exclusions): {len(paths)}",
        f"Root .env tracked: {'YES' if '.env' in paths else 'no'}", "",
        "TRACKED ROOT ENTRIES / FILE COUNTS",
    ]
    rows.extend(f"{count:6d}  {name!r}" for name, count in sorted(counts.items()))
    rows.extend(["", "SELECTED TEXT-FILE INVENTORY", "Bytes | Lines | Repository-relative path"])
    for name in paths:
        if not allowed(name):
            continue
        try:
            raw = local_file(name).read_bytes()
            lines = "binary" if b"\0" in raw else str(len(raw.splitlines()))
            rows.append(f"{len(raw):8d} | {lines:>6} | {name!r}")
        except (OSError, ValueError):
            rows.append(f"unavailable | {name!r}")
    return "\n".join(rows) + "\n"


def selected_sources(names: list[str], paths: set[str]) -> str:
    blocks = ["EXPLICITLY SELECTED SOURCE FILES", "Review every file before sharing. This is not a secret scanner.\n"]
    for name in dict.fromkeys(names):
        if name not in paths or not allowed(name):
            raise ValueError(f"Not an approved tracked text path: {name!r}")
        raw = local_file(name).read_bytes()
        if b"\0" in raw:
            raise ValueError(f"Binary content excluded: {name!r}")
        text = raw.decode("utf-8-sig")
        blocks.extend([
            "=" * 80, f"BEGIN FILE: {name}",
            f"SHA256 (working-tree bytes): {hashlib.sha256(raw).hexdigest()}",
            "=" * 80, text, f"END FILE: {name}", "",
        ])
    return "\n".join(blocks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", action="append", default=[], metavar="FILE",
                        help="Explicit tracked repository-relative text file; repeat as needed. No directories or globs.")
    args = parser.parse_args()
    try:
        paths = tracked_paths()
        report = inventory(paths)
        sources = selected_sources(args.include, set(paths)) if args.include else None
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Review bundle not created: {exc}\n")

    parent = ROOT / "artifacts" / "repo_review"
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("review_%Y%m%dT%H%M%SZ_")
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    (output / "INVENTORY.txt").write_text(report, encoding="utf-8", errors="backslashreplace")
    if sources is not None:
        (output / "SELECTED_SOURCE.txt").write_text(sources, encoding="utf-8")
    print(f"Review folder: {output.relative_to(ROOT)}")
    print("Created INVENTORY.txt (metadata only).")
    if sources is not None:
        print("Created SELECTED_SOURCE.txt (explicitly requested file contents).")
    print("Inspect and redact the generated files locally before uploading.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create a reviewable repository inventory; source sharing is opt-in.

Run: python -m project.tools.bundle_repo
Preview Python paths: python -m project.tools.bundle_repo --list-python
Bundle Python: python -m project.tools.bundle_repo --python
Exclude paths or quoted globs: --exclude 'private/*' --exclude project/experiments/local.py
Add individual approved files: --include docs/ATO_ARCHITECTURE.md --include .gitignore
Only tracked, permitted files can be included. Review before uploading.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from fnmatch import fnmatchcase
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
BLOCKED_PARTS = {".git", "_external", "artifacts", "__pycache__", "_chatgpt_bundle", ".ssh", ".aws", ".azure", ".streamlit", "secrets", "credentials", "venv", ".venv", "node_modules", "build", "dist", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
PRIVATE_BASENAMES = {"readme.md", "license"}
BLOCKED_SUFFIXES = {".pem", ".key", ".pfx", ".p12", ".env"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def tracked_paths() -> list[str]:
    return sorted(set(git("ls-files", "-z").decode("utf-8", errors="surrogateescape").split("\0")) - {""})


def privately_excluded(name: str) -> bool:
    return PurePosixPath(name).name.lower() in PRIVATE_BASENAMES


def excluded(name: str, patterns: list[str]) -> bool:
    # A directory name excludes its entire subtree; globs are repository-relative.
    return privately_excluded(name) or any(
        name == pattern.rstrip("/")
        or name.startswith(pattern.rstrip("/") + "/")
        or fnmatchcase(name, pattern)
        for pattern in patterns
    )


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
    return p.suffix.lower() == ".py" or name in ROOT_TEXT or (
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


def inventory(paths: list[str], patterns: list[str]) -> str:
    env_tracked = ".env" in paths
    paths = [name for name in paths if not excluded(name, patterns)]
    counts = Counter(PurePosixPath(p).parts[0] for p in paths)
    rows = [
        "REPOSITORY REVIEW — METADATA ONLY", "",
        "Index: tracked paths; sizes and line counts: current working tree.",
        "Untracked files, Git history and explicitly excluded filenames are not included.",
        "Review filenames and metadata before sharing.", "",
        f"HEAD: {git('rev-parse', 'HEAD').decode().strip()}",
        f"Tracked file count (after filename exclusions): {len(paths)}",
        f"Root .env tracked: {'YES' if env_tracked else 'no'}", "",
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


def selected_sources(names: list[str], paths: set[str], patterns: list[str]) -> list[str]:
    blocks = []
    for name in dict.fromkeys(names):
        if name not in paths or excluded(name, patterns) or not allowed(name):
            raise ValueError(f"Not an approved tracked text path: {name!r}")
        raw = local_file(name).read_bytes()
        if b"\0" in raw:
            raise ValueError(f"Binary content excluded: {name!r}")
        text = raw.decode("utf-8-sig")
        blocks.append("\n".join([
            "=" * 80, f"BEGIN FILE: {name}",
            f"SHA256 (working-tree bytes): {hashlib.sha256(raw).hexdigest()}",
            f"SIZE_BYTES: {len(raw)}",
            "=" * 80, text, f"END FILE: {name}", "",
        ]))
    return blocks


def split_parts(blocks: list[str], limit: int) -> list[str]:
    # Preserve whole files even if a single file exceeds the target part size.
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for block in blocks:
        if current and size + len(block) + 1 > limit:
            parts.append("\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block) + 1
    if current:
        parts.append("\n".join(current))
    return parts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", action="append", default=[], metavar="FILE",
                        help="Explicit tracked repository-relative text file; repeat as needed. No directories or globs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--python", action="store_true",
                      help="Opt in to all permitted tracked Python files across the repository.")
    mode.add_argument("--list-python", action="store_true",
                      help="Print eligible Python paths only; do not create a bundle.")
    parser.add_argument("--exclude", action="append", default=[], metavar="PATH_OR_GLOB",
                        help="Omit a repository-relative path, directory, or quoted glob. Repeat as needed.")
    parser.add_argument("--max-chars", type=int, default=750_000,
                        help="Approximate maximum source characters per part; files are never split.")
    args = parser.parse_args()
    if args.max_chars <= 10_000:
        parser.error("--max-chars must be greater than 10000")
    if args.list_python and args.include:
        parser.error("--list-python cannot be combined with --include")
    try:
        paths = tracked_paths()
        python_paths = [name for name in paths
                        if PurePosixPath(name).suffix.lower() == ".py"
                        and allowed(name) and not excluded(name, args.exclude)]
        if args.list_python:
            for name in python_paths:
                print(repr(name))
            print(f"{len(python_paths)} eligible tracked Python paths (no source exported).")
            return 0
        report = inventory(paths, args.exclude)
        names = list(dict.fromkeys((python_paths if args.python else []) + args.include))
        if args.python and not python_paths:
            raise ValueError("No eligible tracked Python files found")
        blocks = selected_sources(names, set(paths), args.exclude)
        parts = split_parts(blocks, args.max_chars)
    except (OSError, UnicodeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Review bundle not created: {exc}\n")

    parent = ROOT / "artifacts" / "repo_review"
    if any(path.is_symlink() for path in (parent, parent.parent)):
        parser.exit(1, "Review output directory must not be a symlink.\n")
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("review_%Y%m%dT%H%M%SZ_")
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    (output / "INVENTORY.txt").write_text(report, encoding="utf-8", errors="backslashreplace")
    print(f"Review folder: {output.relative_to(ROOT)}")
    print("Created INVENTORY.txt (metadata only).")
    if parts:
        filenames = ["SELECTED_SOURCE.txt"] if len(parts) == 1 else [
            f"SOURCE_PART_{i:03d}.txt" for i in range(1, len(parts) + 1)
        ]
        for i, (filename, part) in enumerate(zip(filenames, parts), 1):
            header = ("REPOSITORY SOURCE REVIEW — OPT-IN CONTENTS\n"
                      "Paths are repository-relative; contents are from the working tree.\n"
                      f"Part {i} of {len(parts)}; total source files: {len(names)}\n"
                      "Review before sharing. This is not a secret scanner.\n\n")
            (output / filename).write_text(header + part, encoding="utf-8")
            print(f"Created {filename} (source contents).")
        print(f"Source files included: {len(names)}")
    print("Inspect and redact the generated files locally before uploading.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
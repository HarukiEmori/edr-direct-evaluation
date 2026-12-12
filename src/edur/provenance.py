"""Record of a run: which program produced a result, when, and on which device.

The scripts that execute circuits print this record and save it next to the results.  It contains
the repository, the commit and whether the working tree differed from the commit, the versions of the
packages, the times, and for jobs on Quantinuum Nexus the device, the job identifiers, the shots and
the cost.  It contains no host name, user name, absolute path or account name.
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
import time

__all__ = ["ROOT", "now", "program_info", "environment_info", "relative", "show"]

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PACKAGES = ("numpy", "scipy", "pytket", "qnexus", "quantinuum-schemas", "pytket-qiskit", "matplotlib")
_PROGRAM = ("src/", "scripts/", "tests/", "pyproject.toml", "requirements.txt")


def now() -> str:
    """Local time with the UTC offset."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _git(*args: str):
    try:
        out = subprocess.run(("git", "-C", ROOT) + args, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.rstrip("\n") if out.returncode == 0 else None


def program_info() -> dict:
    """Repository, commit, branch, and the files of the program that differ from the commit."""
    url = _git("remote", "get-url", "origin")
    if url:
        url = re.sub(r"//[^/@]+@", "//", url)
        url = re.sub(r"^git@([^:]+):", r"https://\1/", url)
        url = re.sub(r"\.git$", "", url)
    modified = []
    for line in (_git("status", "--porcelain") or "").splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if path.startswith(_PROGRAM):
            modified.append(path)
    return dict(repository=url, commit=_git("rev-parse", "HEAD"), branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
                modified=sorted(modified))


def environment_info() -> dict:
    from importlib import metadata

    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return dict(python=platform.python_version(), system=f"{platform.system()} {platform.machine()}", packages=versions)


def relative(path: str) -> str:
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT) if path.startswith(ROOT + os.sep) else os.path.basename(path)


def show(record: dict, title: str = "Run record") -> None:
    """Print a record as indented text."""
    print(f"== {title} ==")

    def walk(obj, depth):
        pad = "  " * depth
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)) and v:
                    print(f"{pad}{k}:")
                    walk(v, depth + 1)
                else:
                    print(f"{pad}{k}: {v}")
        elif isinstance(obj, list):
            for v in obj:
                if isinstance(v, dict):
                    print(pad + "- " + ", ".join(f"{k}={w}" for k, w in v.items()))
                else:
                    print(f"{pad}- {v}")

    walk(record, 1)

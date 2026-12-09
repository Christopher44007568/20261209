from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


def build_native_library() -> Path:
    build_tmp = ROOT / "build" / "tmp"
    build_tmp.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("TMPDIR", str(build_tmp))
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "build_native.py")],
        check=True,
        cwd=str(ROOT),
        env=env,
    )
    candidates = list((ROOT / "build").glob("liblayoutconv.*"))
    candidates += list((ROOT / "build").glob("layoutconv.dll"))
    if not candidates:
        raise RuntimeError("native build did not produce a layoutconv library")
    return candidates[0]


class BuildPyWithNative(build_py):
    def run(self) -> None:
        super().run()
        library = build_native_library()
        target_dir = Path(self.build_lib) / "layoutconv" / "_lib"
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, target_dir / library.name)


setup(cmdclass={"build_py": BuildPyWithNative})

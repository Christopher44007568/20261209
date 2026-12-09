from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


def build_shared_library() -> Path:
    build_dir = Path(
        os.environ.get("FASTLEX_BUILD_DIR", ROOT / "build-python")
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cmake",
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DFASTLEX_BUILD_TESTS=OFF",
            "-DFASTLEX_BUILD_BENCH=OFF",
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--target",
            "fastlex_shared",
            "--parallel",
        ],
        check=True,
    )
    for name in ("libfastlex.so", "libfastlex.dylib", "fastlex.dll"):
        candidate = build_dir / name
        if candidate.is_file():
            return candidate
    raise RuntimeError("CMake did not produce the fastlex shared library")


class CMakeBuildPy(build_py):
    def run(self):
        super().run()
        library = build_shared_library()
        target = Path(self.build_lib) / "fastlex" / library.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, target)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(cmdclass={"build_py": CMakeBuildPy}, distclass=BinaryDistribution)

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "rust_rollsum" / "Cargo.toml"


def library_name() -> str:
    system = platform.system()
    if system == "Darwin":
        return "librust_rollsum.dylib"
    if system == "Windows":
        return "rust_rollsum.dll"
    return "librust_rollsum.so"


class BuildWithRust(build_py):
    def run(self) -> None:
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(MANIFEST)],
            cwd=ROOT,
            check=True,
        )
        super().run()
        name = library_name()
        source = ROOT / "rust_rollsum" / "target" / "release" / name
        destination = Path(self.build_lib) / "rollsum" / "_lib"
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination / name)


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(
    cmdclass={"build_py": BuildWithRust},
    distclass=BinaryDistribution,
    package_data={"rollsum": ["_lib/*"]},
)

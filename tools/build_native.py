#!/usr/bin/env python3
"""Build the layoutconv native shared library with no third-party Python deps.

This is the single build entry point used by the Makefile, the Python loader
(which auto-builds when the library is missing) and CI scripts. It probes the
compiler for OpenMP support and degrades to a serial build when unavailable.

Usage:
    python3 tools/build_native.py            # build the shared library
    python3 tools/build_native.py --test     # also build the C++ unit test
    python3 tools/build_native.py --clean    # remove build outputs

Environment:
    CXX                 compiler override (default: g++ then clang++)
    LAYOUTCONV_NATIVE   1 (default) -> -march=native; 0 -> generic x86-64
    LAYOUTCONV_JOBS     parallel compile jobs (default: CPU count)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cpp" / "layout_conv.cpp"
HEADER_DIR = ROOT / "include"
TEST_SRC = ROOT / "tests" / "test_c_api.cpp"
BENCH_SRC = ROOT / "bench" / "bench_cpp.cpp"
BUILD_DIR = ROOT / "build"


def library_name() -> str:
    if sys.platform.startswith("linux"):
        return "liblayoutconv.so"
    if sys.platform == "darwin":
        return "liblayoutconv.dylib"
    if sys.platform == "win32":
        return "layoutconv.dll"
    return "liblayoutconv.so"


def find_compiler() -> str:
    configured = os.environ.get("CXX")
    if configured:
        return configured
    for candidate in ("g++", "clang++", "c++"):
        path = shutil.which(candidate)
        if path:
            return path
    raise SystemExit("error: no C++ compiler found (set CXX or install g++)")


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def openmp_flags(compiler: str) -> list[str]:
    """Return -fopenmp when the compiler can link a tiny OpenMP program."""
    probe = BUILD_DIR / "omp_probe.cpp"
    probe.write_text(
        "#if defined(_OPENMP)\n"
        "int main() { return 0; }\n"
        "#else\n"
        "int main() { return 0; }\n"
        "#endif\n"
    )
    probe_bin = BUILD_DIR / "omp_probe_bin"
    result = subprocess.run(
        [compiler, "-fopenmp", "-x", "c++", str(probe), "-o", str(probe_bin)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if result.returncode == 0:
        return ["-fopenmp"]
    print("note: OpenMP unavailable; building serial kernel")
    return []


def common_flags(compiler: str, omp: list[str]) -> list[str]:
    flags = [
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-fPIC",
        "-I", str(HEADER_DIR),
    ]
    native = os.environ.get("LAYOUTCONV_NATIVE", "1")
    if native not in ("0", "false", "False", ""):
        flags.append("-march=native")
    flags.extend(omp)
    extra = os.environ.get("LAYOUTCONV_CXXFLAGS")
    if extra:
        flags.extend(extra.split())
    return flags


def build_library() -> Path:
    compiler = find_compiler()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    omp = openmp_flags(compiler)
    flags = common_flags(compiler, omp)
    output = BUILD_DIR / library_name()
    cmd = [compiler, *flags, "-shared", str(SRC), "-o", str(output)]
    run(cmd)
    print(f"built {output}")
    return output


def build_cpp_test() -> Path:
    compiler = find_compiler()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    omp = openmp_flags(compiler)
    flags = common_flags(compiler, omp)
    output = BUILD_DIR / "test_c_api"
    cmd = [compiler, *flags, str(TEST_SRC), str(SRC), "-o", str(output)]
    run(cmd)
    print(f"built {output}")
    return output


def build_cpp_bench() -> Path:
    compiler = find_compiler()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    omp = openmp_flags(compiler)
    flags = common_flags(compiler, omp)
    output = BUILD_DIR / "bench_cpp"
    cmd = [compiler, *flags, str(BENCH_SRC), str(SRC), "-o", str(output)]
    run(cmd)
    print(f"built {output}")
    return output


def clean() -> None:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    print(f"removed {BUILD_DIR}")


def main(argv: list[str]) -> int:
    args = set(argv[1:])
    if "--clean" in args:
        clean()
        return 0
    # Some sandboxes mount a small/full tmpfs at /tmp; keep compiler temp
    # files on the (typically large) workspace filesystem.
    temp_dir = BUILD_DIR / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(temp_dir))
    build_library()
    if "--test" in args:
        binary = build_cpp_test()
        run([str(binary)])
    if "--bench" in args:
        binary = build_cpp_bench()
        run([str(binary)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

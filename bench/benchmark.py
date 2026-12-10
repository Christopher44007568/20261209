#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import resource
import statistics
import sys
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stringdict import StringDictionary  # noqa: E402


GATE_MIN_GBPS = 1.0
MAX_MEMORY_RATIO = 0.4
VOCABULARY_SIZE = 200_000
TOKEN_LINE_BYTES = 14

PROFILES = {
    "quick": {"requested_mib": 64, "warm_passes": 3, "workers": 4},
    "standard": {"requested_mib": 256, "warm_passes": 5, "workers": 4},
    "acceptance": {"requested_mib": 1024, "warm_passes": 9, "workers": 8},
}


def build_corpus(target_bytes: int, vocabulary_size: int = VOCABULARY_SIZE):
    vocabulary = [f"token_{index:07d}\n".encode("ascii") for index in range(vocabulary_size)]
    block = b"".join(vocabulary)
    if len(block) != vocabulary_size * TOKEN_LINE_BYTES:
        raise RuntimeError("unexpected benchmark vocabulary block size")
    repeats, remainder = divmod(target_bytes, len(block))
    corpus = block * repeats + block[:remainder]
    if len(corpus) != target_bytes:
        raise RuntimeError("benchmark corpus length mismatch")
    newline_count = corpus.count(b"\n")
    token_count = newline_count + (0 if corpus.endswith(b"\n") else 1)
    workload = {
        "requestedBytesMib": target_bytes // (1024 * 1024),
        "originalBytes": target_bytes,
        "vocabularySize": vocabulary_size,
        "tokenCount": token_count,
        "tokenBytesPerTokenApprox": target_bytes / token_count,
        "vocabularyBlockBytes": len(block),
        "newlineCount": newline_count,
        "construction": "cyclic token_0000000..token_0199999 13-byte lines; exact byte truncation",
    }
    return corpus, workload


def expected_sample_token(corpus: bytes, token_position: int, token_count: int) -> bytes:
    if token_position == token_count - 1:
        return corpus[(token_count - 1) * TOKEN_LINE_BYTES :]
    start = token_position * TOKEN_LINE_BYTES
    return corpus[start : start + TOKEN_LINE_BYTES - 1]


def sample_positions(token_count: int) -> list[int]:
    positions = {0, 1, VOCABULARY_SIZE - 1, VOCABULARY_SIZE, VOCABULARY_SIZE + 1}
    positions.update({token_count - 3, token_count - 2, token_count - 1})
    rng = random.Random(20261210)
    positions.update(rng.randrange(token_count) for _ in range(256))
    return sorted(position for position in positions if 0 <= position < token_count)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_benchmark(profile: str, output: Path, workers_override: int | None, result_kind: str) -> int:
    config = PROFILES[profile]
    target_bytes = config["requested_mib"] * 1024 * 1024
    warm_passes = config["warm_passes"]
    workers = workers_override or config["workers"]

    corpus, workload = build_corpus(target_bytes)
    workload["warmPasses"] = warm_passes
    dictionary = StringDictionary(expected_tokens=VOCABULARY_SIZE)

    cold_started = time.perf_counter()
    cold_view = dictionary.encode_bytes(corpus)
    cold_seconds = time.perf_counter() - cold_started
    token_count = len(cold_view)
    if token_count != workload["tokenCount"]:
        raise RuntimeError(f"token count mismatch: {token_count} != {workload['tokenCount']}")
    del cold_view

    output_ids = array("I", [0]) * token_count
    reference_ids = array("I", [0]) * token_count
    reference_count, reference_checksum = dictionary.encode_into(
        corpus, reference_ids, create=False, compute_checksum=True, workers=1
    )
    if reference_count != token_count or reference_checksum is None:
        raise RuntimeError("serial reference encoding failed")

    dictionary.encode_into(corpus, output_ids, create=False, workers=workers)
    warm_seconds: list[float] = []
    for _ in range(warm_passes):
        started = time.perf_counter()
        count, _ = dictionary.encode_into(corpus, output_ids, create=False, workers=workers)
        warm_seconds.append(time.perf_counter() - started)
        if count != token_count:
            raise RuntimeError(f"warm token count mismatch: {count} != {token_count}")

    single_thread_seconds: list[float] = []
    for _ in range(min(3, warm_passes)):
        started = time.perf_counter()
        count, _ = dictionary.encode_into(corpus, output_ids, create=False, workers=1)
        single_thread_seconds.append(time.perf_counter() - started)
        if count != token_count:
            raise RuntimeError("single-thread token count mismatch")

    stable_repeated_encoding = output_ids == reference_ids
    roundtrip_sample_ok = True
    sampled = 0
    sample_errors: list[str] = []
    for position in sample_positions(token_count):
        sampled += 1
        identifier = output_ids[position]
        actual = dictionary.decode_bytes(identifier)
        expected = expected_sample_token(corpus, position, token_count)
        if actual != expected:
            roundtrip_sample_ok = False
            sample_errors.append(f"position={position} id={identifier} expected={expected!r} actual={actual!r}")
            if len(sample_errors) >= 5:
                break

    memory = dictionary.memory_stats()
    dictionary_bytes = memory["dictionary_allocated_bytes"]
    memory_ratio = dictionary_bytes / target_bytes
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    warm_rates = [target_bytes / seconds / 1e9 for seconds in warm_seconds]
    single_rates = [target_bytes / seconds / 1e9 for seconds in single_thread_seconds]
    median_warm = statistics.median(warm_rates)
    median_single = statistics.median(single_rates)
    correctness_passed = (
        token_count == workload["tokenCount"]
        and stable_repeated_encoding
        and roundtrip_sample_ok
        and memory["record_count"] == VOCABULARY_SIZE + 1
    )
    memory_passed = memory_ratio <= MAX_MEMORY_RATIO
    throughput_passed = median_warm >= GATE_MIN_GBPS
    passed = correctness_passed and memory_passed and throughput_passed

    payload = {
        "generatedAtUnix": int(time.time()),
        "profile": profile,
        "resultKind": result_kind,
        "workers": workers,
        "requirements": {
            "minEncodingGBps": GATE_MIN_GBPS,
            "maxDictionaryMemoryRatio": MAX_MEMORY_RATIO,
        },
        "workload": workload,
        "throughput": {
            "buildPassGBps": target_bytes / cold_seconds / 1e9,
            "buildPassSeconds": cold_seconds,
            "coldGBps": target_bytes / cold_seconds / 1e9,
            "coldSeconds": cold_seconds,
            "warmGBps": warm_rates,
            "warmSeconds": warm_seconds,
            "medianWarmGBps": median_warm,
            "minimumWarmGBps": min(warm_rates),
            "bestWarmGBps": max(warm_rates),
            "singleThreadMedianWarmGBps": median_single,
            "singleThreadWarmGBps": single_rates,
            "gateMetric": "medianWarmGBps >= minEncodingGBps",
            "passed": throughput_passed,
        },
        "memory": {
            "dictionaryAllocatedBytes": dictionary_bytes,
            "dictionaryLogicalBytes": memory["table_capacity"] * 4
            + memory["record_count"] * 24
            + memory["pool_used_bytes"],
            "poolBytes": memory["pool_used_bytes"],
            "recordCount": memory["record_count"],
            "tableCapacity": memory["table_capacity"],
            "ratioAllocatedToOriginal": memory_ratio,
            "ratioLogicalToOriginal": (
                memory["table_capacity"] * 4 + memory["record_count"] * 24 + memory["pool_used_bytes"]
            ) / target_bytes,
            "peakRssKib": peak_rss_kib,
            "passed": memory_passed,
        },
        "correctness": {
            "tokenCountMatch": token_count == workload["tokenCount"],
            "stableRepeatedEncoding": stable_repeated_encoding,
            "roundtripSampleOk": roundtrip_sample_ok,
            "roundtripSamples": sampled,
            "sampleErrors": sample_errors,
            "vocabularyInserted": memory["record_count"],
            "passed": correctness_passed,
        },
        "passed": passed,
    }
    write_json(output, payload)
    dictionary.close()

    print(
        f"profile={profile} workers={workers} tokens={token_count} "
        f"median={median_warm:.3f} GB/s "
        f"single={median_single:.3f} GB/s "
        f"memoryRatio={memory_ratio:.4%} passed={passed}"
    )
    if sample_errors:
        print("sample errors:", sample_errors)
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="StringDictionary throughput and correctness benchmark")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="acceptance")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "acceptance.json")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--result-kind", default="parallel-into")
    args = parser.parse_args(argv)
    return run_benchmark(args.profile, args.output, args.workers, args.result_kind)


if __name__ == "__main__":
    raise SystemExit(main())

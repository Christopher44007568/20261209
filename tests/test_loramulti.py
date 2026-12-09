import unittest
from array import array

from loramulti import (
    AdapterHub,
    LoraConfig,
    MergeOrderError,
    UnknownAdapterError,
)
from loramulti.benchmark import BenchmarkConfig, run_benchmark


def output_bytes(values):
    return array("d", values).tobytes()


class LoraMultiContractTests(unittest.TestCase):
    def test_default_parameter_layout_matches_slo_bank(self):
        hub = AdapterHub.with_adapters(4, LoraConfig())
        self.assertEqual(hub.parameter_count(), 298_112)
        self.assertEqual(hub.adapter_parameter_count(), 53_248)
        self.assertEqual(hub.adapters[0].parameter_count, 13_312)
        self.assertEqual(len(hub.model.target_refs()), 8)

    def test_merge_unmerge_restores_bits_and_output(self):
        config = LoraConfig()
        hub = AdapterHub.with_adapters(4, config)
        names = list(hub.adapter_names)
        tokens = [0, 1, 2]
        base_fingerprint = hub.base_fingerprint()
        base_output = hub.forward(tokens)
        base_bytes = output_bytes(base_output)

        result = hub.merge(names)
        self.assertEqual(result.merged, tuple(names))
        self.assertNotEqual(hub.fingerprint(), base_fingerprint)

        remerge = hub.merge(names)
        self.assertEqual(remerge.merged, ())
        self.assertEqual(set(remerge.skipped), set(names))
        self.assertEqual(hub.fingerprint(), result.fingerprint)

        unmerge = hub.unmerge_all()
        self.assertTrue(unmerge.restored)
        self.assertEqual(hub.fingerprint(), base_fingerprint)
        self.assertEqual(output_bytes(hub.forward(tokens)), base_bytes)

    def test_repeated_cycles_are_stable(self):
        hub = AdapterHub.with_adapters(4, LoraConfig())
        names = list(hub.adapter_names)
        tokens = [0, 1, 2]
        base_bytes = output_bytes(hub.forward(tokens))
        merged_fingerprints = []

        for _ in range(4):
            hub.merge(names)
            merged_fingerprints.append(hub.fingerprint())
            hub.unmerge_all()
            self.assertEqual(output_bytes(hub.forward(tokens)), base_bytes)

        self.assertEqual(len(set(merged_fingerprints)), 1)

    def test_dynamic_apply_matches_baked_merge(self):
        config = LoraConfig()
        names = list(AdapterHub.with_adapters(4, config).adapter_names)
        tokens = [0, 1, 2]

        apply_hub = AdapterHub.with_adapters(4, config)
        applied = apply_hub.apply(tokens, names)

        merged_hub = AdapterHub.with_adapters(4, config)
        merged_hub.merge(names)
        merged_output = merged_hub.forward(tokens)

        max_diff = max(abs(a - b) for a, b in zip(applied, merged_output))
        self.assertLess(max_diff, 1e-10)

    def test_suffix_unmerge_matches_partial_merge(self):
        config = LoraConfig()
        names = list(AdapterHub.with_adapters(4, config).adapter_names)
        hub = AdapterHub.with_adapters(4, config)
        hub.merge(names)

        result = hub.unmerge([names[2], names[3]])
        self.assertFalse(result.rebuilt)
        self.assertEqual(hub.merged_adapters, (names[0], names[1]))

        expected = AdapterHub.with_adapters(4, config)
        expected.merge([names[0], names[1]])
        self.assertEqual(hub.fingerprint(), expected.fingerprint())
        self.assertEqual(hub.forward([0, 1, 2]), expected.forward([0, 1, 2]))

        self.assertTrue(hub.unmerge_all().restored)

    def test_middle_removal_rebuilds_remaining_order(self):
        config = LoraConfig()
        names = list(AdapterHub.with_adapters(4, config).adapter_names)
        hub = AdapterHub.with_adapters(4, config)
        hub.merge(names)

        result = hub.unmerge([names[1], names[3]])
        self.assertTrue(result.rebuilt)
        self.assertEqual(hub.merged_adapters, (names[0], names[2]))

        expected = AdapterHub.with_adapters(4, config)
        expected.merge([names[0], names[2]])
        self.assertEqual(hub.fingerprint(), expected.fingerprint())
        self.assertEqual(hub.forward([0, 1, 2]), expected.forward([0, 1, 2]))

        self.assertTrue(hub.unmerge_all().restored)

    def test_unknown_and_inactive_adapters_raise(self):
        hub = AdapterHub.with_adapters(4, LoraConfig())
        names = list(hub.adapter_names)

        with self.assertRaises(UnknownAdapterError):
            hub.merge("missing-adapter")

        hub.merge(names[:1])
        with self.assertRaises(MergeOrderError):
            hub.unmerge([names[1]])

    def test_non_default_rank_and_shape_cycles(self):
        config = LoraConfig(
            hidden=32,
            intermediate=64,
            n_blocks=1,
            vocab=10,
            rank=2,
            alpha=4.0,
            seed=7,
        )
        hub = AdapterHub.with_adapters(3, config)
        names = list(hub.adapter_names)
        tokens = [0, 3, 9]

        self.assertEqual(hub.parameter_count(), 6_464)
        self.assertEqual(hub.adapters[0].parameter_count, 640)
        base_bytes = output_bytes(hub.forward(tokens))

        hub.merge(names)
        merged_fingerprint = hub.fingerprint()
        hub.unmerge_all()
        self.assertEqual(hub.fingerprint(), hub.base_fingerprint())
        self.assertEqual(output_bytes(hub.forward(tokens)), base_bytes)

        apply_hub = AdapterHub.with_adapters(3, config)
        applied = apply_hub.apply(tokens, names)
        merged_hub = AdapterHub.with_adapters(3, config)
        merged_hub.merge(names)
        merged_output = merged_hub.forward(tokens)
        self.assertLess(
            max(abs(a - b) for a, b in zip(applied, merged_output)), 1e-10
        )
        self.assertNotEqual(merged_hub.fingerprint(), hub.base_fingerprint())
        self.assertEqual(merged_hub.fingerprint(), merged_fingerprint)

    def test_quick_benchmark_reports_gates(self):
        report = run_benchmark(
            BenchmarkConfig(requests=8, warmup=1), write=False
        )
        self.assertTrue(report["contracts_passed"], report["contracts"])
        self.assertTrue(report["passed"], report)
        self.assertLess(report["latency"]["p95_ms"], 200.0)
        self.assertLessEqual(report["memory"]["tool_overhead_ratio"], 0.2)


if __name__ == "__main__":
    unittest.main()

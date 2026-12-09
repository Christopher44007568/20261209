use mergeable_bloom::{
    MergeableBloomSummary, SummaryConfig, SummaryError, DEFAULT_PROBES, DEFAULT_SEED,
};

fn deterministic_keys(count: u64, seed: u64) -> impl Iterator<Item = u64> {
    let mut state = seed;
    std::iter::from_fn(move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Some(value ^ (value >> 31))
    })
    .take(count as usize)
}

#[test]
fn basic_byte_and_integer_keys() {
    let mut summary = MergeableBloomSummary::new(128);
    summary.insert_u64(42);
    summary.insert_bytes(b"user-session-0001");
    summary.insert("user-session-0002");
    summary.insert("xz");

    assert!(summary.contains_u64(42));
    assert!(summary.contains_bytes(b"user-session-0001"));
    assert!(summary.contains("user-session-0002"));
    assert!(summary.contains("xz"));
    assert!(!summary.contains_u64(43));
    assert!(!summary.contains_bytes(b"user-session-missing"));
}

#[test]
fn zero_false_negatives_for_large_integer_set() {
    let count = 200_000u64;
    let mut summary = MergeableBloomSummary::with_capacity(count as usize).unwrap();
    for key in 0..count {
        summary.insert_u64(key);
    }
    for key in 0..count {
        assert!(summary.contains_u64(key), "missing inserted key {key}");
    }
}

#[test]
fn repeated_insert_and_self_merge_are_idempotent() {
    let mut first = MergeableBloomSummary::new(10_000);
    for key in deterministic_keys(20_000, 0x1234) {
        first.insert_u64(key);
        first.insert_u64(key);
    }

    let snapshot = first.encode();
    let mut duplicate = first.clone();
    duplicate.merge(&first).unwrap();
    assert_eq!(duplicate.encode(), snapshot);

    for key in deterministic_keys(20_000, 0x1234) {
        assert!(first.contains_u64(key));
    }
}

#[test]
fn merge_order_is_irrelevant_and_matches_direct_summary() {
    let total = 120_000usize;
    let keys: Vec<u64> = (0..total as u64).collect();
    let direct = {
        let mut summary = MergeableBloomSummary::with_capacity(total).unwrap();
        for key in &keys {
            summary.insert_u64(*key);
        }
        summary
    };

    let shard_count = 8usize;
    let mut shards = Vec::with_capacity(shard_count);
    for shard in 0..shard_count {
        let mut summary = MergeableBloomSummary::with_capacity(total).unwrap();
        for (index, key) in keys.iter().enumerate() {
            if index % shard_count == shard {
                summary.insert_u64(*key);
            }
        }
        shards.push(summary);
    }

    let orders: [Vec<usize>; 3] = [
        (0..shard_count).collect(),
        (0..shard_count).rev().collect(),
        vec![5, 0, 7, 2, 3, 1, 6, 4],
    ];
    for order in orders {
        let mut merged = shards[order[0]].clone();
        for &index in &order[1..] {
            merged.merge(&shards[index]).unwrap();
        }
        assert_eq!(merged.encode(), direct.encode());
        for key in &keys {
            assert!(merged.contains_u64(*key));
        }
    }

    let combined = MergeableBloomSummary::merge_many(&shards).unwrap();
    assert_eq!(combined.encode(), direct.encode());
}

#[test]
fn overlapping_and_identical_shards_merge_without_false_negatives() {
    let mut shards = Vec::new();
    for shard_index in 0..4u64 {
        let mut summary = MergeableBloomSummary::new(10_000);
        for common in 0..1_000u64 {
            summary.insert_u64(common);
        }
        for local in 0..2_000u64 {
            summary.insert_u64(10_000 + shard_index * 2_000 + local);
        }
        shards.push(summary);
    }
    let merged = MergeableBloomSummary::merge_many(&shards).unwrap();
    for common in 0..1_000u64 {
        assert!(merged.contains_u64(common));
    }
    for shard_index in 0..4u64 {
        for local in 0..2_000u64 {
            assert!(merged.contains_u64(10_000 + shard_index * 2_000 + local));
        }
    }

    let identical = shards[0].clone();
    let merged_identical =
        MergeableBloomSummary::merge_many(&(0..16).map(|_| identical.clone()).collect::<Vec<_>>())
            .unwrap();
    assert_eq!(merged_identical.encode(), identical.encode());
}

#[test]
fn encoding_roundtrip_and_checksum_reject_corruption() {
    let mut summary = MergeableBloomSummary::with_capacity(5_000).unwrap();
    for key in deterministic_keys(5_000, 0xabcdef) {
        summary.insert_u64(key);
    }
    summary.insert_bytes(b"mergeable-summary");

    let encoded = summary.encode();
    let decoded = MergeableBloomSummary::decode(&encoded).unwrap();
    assert_eq!(decoded, summary);

    let mut corrupted = encoded.clone();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0xff;
    assert!(matches!(
        MergeableBloomSummary::decode(&corrupted),
        Err(SummaryError::InvalidEncoding { .. })
    ));

    assert!(MergeableBloomSummary::decode(&encoded[..16]).is_err());
}

#[test]
fn incompatible_configs_cannot_merge() {
    let first = MergeableBloomSummary::new(1_000);
    let other_seed = MergeableBloomSummary::with_config(
        SummaryConfig::for_capacity(1_000, DEFAULT_PROBES, DEFAULT_SEED ^ 1).unwrap(),
        1_000,
    )
    .unwrap();
    let other_probes = MergeableBloomSummary::with_config(
        SummaryConfig::for_capacity(1_000, 6, DEFAULT_SEED).unwrap(),
        1_000,
    )
    .unwrap();
    let other_size = MergeableBloomSummary::with_capacity(2_000).unwrap();

    let mut merged = first.clone();
    assert!(merged.merge(&other_seed).is_err());
    assert!(merged.merge(&other_probes).is_err());
    assert!(merged.merge(&other_size).is_err());
    assert_eq!(merged.encode(), first.encode());
}

#[test]
fn observed_false_positive_rate_is_well_below_one_percent() {
    let inserted = 1_000_000usize;
    let queried_absent = 1_000_000usize;
    let mut summary = MergeableBloomSummary::with_capacity(inserted).unwrap();

    for key in 0..inserted as u64 {
        summary.insert_u64(key);
    }
    for key in 0..inserted as u64 {
        assert!(summary.contains_u64(key));
    }

    let mut false_positives = 0usize;
    for index in 0..queried_absent as u64 {
        let absent_key = (1u64 << 63).wrapping_add(index);
        if summary.contains_u64(absent_key) {
            false_positives += 1;
        }
    }

    let rate = false_positives as f64 / queried_absent as f64;
    assert!(
        rate < 0.01,
        "observed FPR {rate:.6} ({false_positives}/{queried_absent})"
    );
}

#[test]
fn bitmap_allocation_remains_fixed_under_more_inserts_and_merges() {
    let mut summary = MergeableBloomSummary::with_capacity(100_000).unwrap();
    let initial_bytes = summary.bitmap_bytes();
    assert_eq!(initial_bytes, 4_096 * 64);

    for key in deterministic_keys(500_000, 0x77) {
        summary.insert_u64(key);
    }

    let empty_shard = MergeableBloomSummary::with_capacity(100_000).unwrap();
    summary.merge(&empty_shard).unwrap();

    assert_eq!(summary.bitmap_bytes(), initial_bytes);
    assert_eq!(
        summary.memory_usage_bytes(),
        initial_bytes + std::mem::size_of::<MergeableBloomSummary>()
    );
}

#[test]
fn memory_limit_constructor_enforces_hard_bitmap_budget() {
    let summary = MergeableBloomSummary::with_memory_limit(100_000, 256 * 1024).unwrap();
    assert!(summary.bitmap_bytes() <= 256 * 1024);

    let error = MergeableBloomSummary::with_memory_limit(1_000_000, 1024).unwrap_err();
    assert!(matches!(error, SummaryError::MemoryLimitExceeded { .. }));

    assert!(SummaryConfig::fixed_memory(192, DEFAULT_PROBES, DEFAULT_SEED).is_err());
    assert!(SummaryConfig::fixed_memory(64, DEFAULT_PROBES, DEFAULT_SEED).is_ok());
    assert!(SummaryConfig::fixed_memory(128, DEFAULT_PROBES, DEFAULT_SEED).is_ok());
}

#[test]
fn batch_prefetch_matches_scalar_results_and_encoding() {
    let count = 200_000usize;
    let keys: Vec<u64> = (0..count as u64).collect();
    let mut scalar = MergeableBloomSummary::with_capacity(count).unwrap();
    for key in &keys {
        scalar.insert_u64(*key);
    }

    let absent: Vec<u64> = (0..100_000u64).map(|index| (1u64 << 63) | index).collect();
    let scalar_false_positives = absent
        .iter()
        .filter(|key| scalar.contains_u64(**key))
        .count() as u64;

    for distance in [0usize, 1, 2, 7, 31, 32, 64, 128] {
        let present_hits = scalar.count_u64_batch_prefetched(&keys, distance);
        assert_eq!(present_hits, count as u64, "distance={distance}");

        let batch_false_positives = scalar.count_u64_batch_prefetched(&absent, distance);
        assert_eq!(
            batch_false_positives, scalar_false_positives,
            "distance={distance}"
        );
    }

    let mut batch = MergeableBloomSummary::with_capacity(count).unwrap();
    batch.insert_u64_batch_prefetched(&keys, 64);
    assert_eq!(batch.encode(), scalar.encode());

    batch.insert_u64_batch_prefetched(&[], 32);
    assert_eq!(batch.encode(), scalar.encode());
}

use neighbor_distance_summary::{
    count_rank_inversions, generate_uniform_vectors, DeterministicRng, DistanceSummary,
    NeighborIndex, VectorTable,
};
use std::collections::HashSet;

fn table(rows: Vec<Vec<f32>>) -> VectorTable {
    let dimension = rows[0].len();
    let values = rows.into_iter().flatten().collect();
    VectorTable::new(dimension, values).unwrap()
}

fn assert_ranking_matches(index: &NeighborIndex, query: &[f32], k: usize) {
    let actual = index.query_top_k(query, k).unwrap();
    let expected = index.brute_force_top_k(query, k).unwrap();
    assert_eq!(actual.len(), expected.len());
    let expected_order: Vec<u32> = expected.iter().map(|hit| hit.id).collect();
    assert_eq!(
        actual.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        expected_order
    );
    for (actual_hit, expected_hit) in actual.iter().zip(expected.iter()) {
        assert_eq!(actual_hit.id, expected_hit.id);
        assert!((actual_hit.distance_squared - expected_hit.distance_squared).abs() < 1e-10);
    }
    assert_eq!(count_rank_inversions(&actual, &expected_order), 0);
}

#[test]
fn exact_euclidean_order_and_deterministic_ties() {
    let index = NeighborIndex::build(table(vec![vec![0.0, 0.0], vec![10.0, 0.0], vec![3.0, 4.0]]));

    let hits = index.query_top_k(&[0.0, 0.0], 2).unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert!((hits[0].distance_squared - 0.0).abs() < 1e-12);
    assert!((hits[1].distance_squared - 25.0).abs() < 1e-12);

    let tied = NeighborIndex::build(table(vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![-1.0, 0.0]]));
    let tied_hits = tied.query_top_k(&[0.0, 0.0], 2).unwrap();
    assert_eq!(
        tied_hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!((tied_hits[1].distance_squared - 1.0).abs() < 1e-12);
}

#[test]
fn deletions_are_persistent_and_never_revive() {
    let index = NeighborIndex::build(table(vec![vec![0.0, 0.0], vec![10.0, 0.0], vec![3.0, 4.0]]));
    let encoded = index.summary().encode().unwrap();

    let mut index = index;
    assert!(index.delete(2));
    assert!(!index.delete(2));
    assert!(index.summary().is_deleted(2));

    let hits = index.query_top_k(&[0.0, 0.0], 3).unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!(hits.iter().all(|hit| hit.id != 2));

    let decoded_summary = DistanceSummary::decode(&encoded).unwrap();
    assert!(!decoded_summary.is_deleted(2));
    let encoded_after_delete = index.summary().encode().unwrap();
    let restored_summary = DistanceSummary::decode(&encoded_after_delete).unwrap();
    assert!(restored_summary.is_deleted(2));

    let (store, _) = index.into_parts();
    let restored = NeighborIndex::from_parts(store, restored_summary);
    let restored_hits = restored.query_top_k(&[0.0, 0.0], 3).unwrap();
    assert_eq!(
        restored_hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        vec![0, 1]
    );
}

#[test]
fn integer_affine_transform_preserves_relative_order() {
    let index = NeighborIndex::build(table(vec![vec![0.0, 0.0], vec![10.0, 0.0], vec![3.0, 4.0]]));
    let transformed = index.affine_transformed(2.0, &[1.0, 1.0]).unwrap();
    let hits = transformed.query_top_k(&[1.0, 1.0], 3).unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        vec![0, 2, 1]
    );
    assert!((hits[1].distance_squared - 100.0).abs() < 1e-10);
    assert!((hits[2].distance_squared - 400.0).abs() < 1e-10);
}

#[test]
fn randomized_queries_deletes_persistence_and_float_affine_match_oracle() {
    let count = 320;
    let dimension = 8;
    let values = generate_uniform_vectors(count, dimension, 5_0058);
    let mut index = NeighborIndex::build(VectorTable::new(dimension, values).unwrap());
    let mut rng = DeterministicRng::new(0x51a_0058);

    let queries: Vec<Vec<f32>> = (0..40)
        .map(|_| (0..dimension).map(|_| rng.uniform(-2.0, 2.0)).collect())
        .collect();
    for query in &queries {
        assert_ranking_matches(&index, query, 24);
    }

    let mut deleted = HashSet::new();
    while deleted.len() < 24 {
        deleted.insert((rng.next_u64() as u32) % count as u32);
    }
    for id in &deleted {
        assert!(index.delete(*id));
    }
    for query in &queries {
        assert_ranking_matches(&index, query, 24);
        let hits = index.query_top_k(query, 24).unwrap();
        assert!(hits.iter().all(|hit| !deleted.contains(&hit.id)));
    }

    let summary_bytes = index.summary().encode().unwrap();
    let decoded = DistanceSummary::decode(&summary_bytes).unwrap();
    let (store, _) = index.into_parts();
    let restored = NeighborIndex::from_parts(store, decoded);
    for query in &queries {
        assert_ranking_matches(&restored, query, 24);
    }

    let scale = 2.375_f32;
    let translation: Vec<f32> = (0..dimension).map(|_| rng.uniform(-3.0, 3.0)).collect();
    let transformed = restored
        .clone()
        .affine_transformed(scale, &translation)
        .unwrap();
    let transformed_queries: Vec<Vec<f32>> = queries
        .iter()
        .map(|query| {
            query
                .iter()
                .zip(&translation)
                .map(|(value, shift)| value * scale + shift)
                .collect()
        })
        .collect();
    for query in &transformed_queries {
        assert_ranking_matches(&transformed, query, 24);
        let hits = transformed.query_top_k(query, 24).unwrap();
        assert!(hits.iter().all(|hit| !deleted.contains(&hit.id)));
    }
}

#[test]
fn compact_summary_is_below_thirty_percent() {
    let count = 10_000;
    let dimension = 64;
    let store =
        VectorTable::new(dimension, generate_uniform_vectors(count, dimension, 42)).unwrap();
    let index = NeighborIndex::build(store);
    let original_bytes = count * dimension * std::mem::size_of::<f32>();
    let summary_bytes = index.summary().encode().unwrap().len();
    assert!(summary_bytes <= (original_bytes * 30).div_ceil(100));
}

#[test]
fn dynamic_add_uses_existing_block_and_keeps_exact_order() {
    let mut index = NeighborIndex::build(table(vec![vec![0.0, 0.0]]));
    let id = index.add(&[5.0, 5.0]).unwrap();
    assert_eq!(id, 1);
    let hits = index.query_top_k(&[0.0, 0.0], 2).unwrap();
    assert_eq!(
        hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!((hits[1].distance_squared - 50.0).abs() < 1e-10);
}

#[test]
fn encoding_rejects_truncated_and_corrupt_buffers() {
    let index = NeighborIndex::build(table(vec![vec![0.0, 1.0], vec![2.0, 3.0]]));
    let mut bytes = index.summary().encode().unwrap();
    assert!(DistanceSummary::decode(&bytes[..bytes.len() - 1]).is_err());
    bytes[0] ^= 0xff;
    assert!(DistanceSummary::decode(&bytes).is_err());
}

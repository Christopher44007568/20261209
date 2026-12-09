use neighbor_distance_summary::{DistanceSummary, NeighborIndex, VectorTable};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let values = vec![0.0_f32, 0.0, 10.0, 0.0, 3.0, 4.0];
    let store = VectorTable::new(2, values)?;
    let index = NeighborIndex::build(store);

    let hits = index.query_top_k(&[0.0, 0.0], 2)?;
    assert_eq!(hits[0].id, 0);
    assert_eq!(hits[1].id, 2);

    let blob = index.summary().encode()?;
    let summary = DistanceSummary::decode(&blob)?;
    let (store, _original_summary) = index.into_parts();
    let restored = NeighborIndex::from_parts(store, summary);
    let restored_hits = restored.query_top_k(&[0.0, 0.0], 2)?;
    assert_eq!(restored_hits[0].id, hits[0].id);

    println!("basic example ok: {:?}", restored_hits);
    Ok(())
}

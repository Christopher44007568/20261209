pub mod batch;
pub mod gen;
pub mod graph;
pub mod reference;

#[cfg(test)]
mod tests {
    use crate::batch::{BatchProcessor, Fingerprint};
    use crate::gen::{generate_graph, generate_queries};
    use crate::graph::Graph;
    use crate::reference::reference_visited;

    /// Graph layout (directed):
    /// 0 -> {1, 2}, 1 -> {2}, 2 -> {0}, 3 -> {4}, 4 -> {}, 5 -> {}
    fn sample_graph() -> Graph {
        Graph::from_adjacency(&[vec![1, 2], vec![2], vec![0], vec![4], vec![], vec![]])
    }

    fn assert_set_eq(actual: &[u32], expected: &[u32]) {
        let mut a = actual.to_vec();
        let mut b = expected.to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
    }

    #[test]
    fn reference_matches_known_components() {
        let graph = sample_graph();
        assert_set_eq(&reference_visited(&graph, &[0]), &[0, 1, 2]);
        assert_set_eq(&reference_visited(&graph, &[3]), &[3, 4]);
        assert_set_eq(&reference_visited(&graph, &[5]), &[5]);
    }

    #[test]
    fn multi_sources_dedup_and_merge() {
        let graph = sample_graph();
        let reference = reference_visited(&graph, &[0, 3, 1]);
        assert_set_eq(&reference, &[0, 1, 2, 3, 4]);

        let mut processor = BatchProcessor::new(&graph);
        let mut out = Vec::new();
        processor.run_group_collect(&[0, 3, 1], 1, &mut out);
        assert_set_eq(&out, &reference);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn duplicate_and_out_of_range_sources_are_ignored() {
        let graph = sample_graph();
        let reference = reference_visited(&graph, &[2, 2, u32::MAX, 6]);

        let mut processor = BatchProcessor::new(&graph);
        let mut out = Vec::new();
        let fingerprint = processor.run_group_collect(&[2, 2, u32::MAX, 6], 1, &mut out);
        assert_set_eq(&out, &reference);
        assert_eq!(fingerprint, Fingerprint::of_nodes(&reference));
    }

    #[test]
    fn repeated_groups_keep_correct_epochs() {
        let graph = sample_graph();
        let queries = vec![vec![0], vec![3], vec![0, 5], vec![2]];

        let mut processor = BatchProcessor::new(&graph);
        let mut out = Vec::new();
        for (i, sources) in queries.iter().enumerate() {
            let epoch = (i + 1) as u32;
            processor.run_group_collect(sources, epoch, &mut out);
            assert_set_eq(&out, &reference_visited(&graph, sources));
        }
    }

    #[test]
    fn fingerprints_match_reference_on_generated_graph() {
        let graph = generate_graph(2_000, 8, 6, 2, 42);
        let queries = generate_queries(200, 3, graph.node_count, 42);
        let mut processor = BatchProcessor::new(&graph);

        for (i, sources) in queries.iter().enumerate() {
            let reference = reference_visited(&graph, sources);
            let fingerprint = processor.run_all(&[sources.clone()], i as u32);
            assert_eq!(fingerprint[0], Fingerprint::of_nodes(&reference));
        }
    }
}

use std::process::ExitCode;
use std::time::Instant;

use graph_batch::batch::{BatchProcessor, Fingerprint};
use graph_batch::gen::{generate_graph, generate_queries};
use graph_batch::reference::reference_visited;

struct Config {
    nodes: u32,
    groups: usize,
    sources: usize,
    clusters: u32,
    degree: u32,
    cross: u32,
    trials: usize,
    seed: u64,
    verify: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            nodes: 100_000,
            groups: 1_000,
            sources: 3,
            clusters: 64,
            degree: 8,
            cross: 0,
            trials: 3,
            seed: 20261209,
            verify: true,
        }
    }
}

fn parse_args() -> Config {
    let mut config = Config::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--no-verify" => config.verify = false,
            option => {
                let value = args
                    .next()
                    .unwrap_or_else(|| panic!("option {option} requires a value"));
                match option {
                    "--nodes" => config.nodes = value.parse().unwrap(),
                    "--groups" => config.groups = value.parse().unwrap(),
                    "--sources" => config.sources = value.parse().unwrap(),
                    "--clusters" => config.clusters = value.parse().unwrap(),
                    "--degree" => config.degree = value.parse().unwrap(),
                    "--cross" => config.cross = value.parse().unwrap(),
                    "--trials" => config.trials = value.parse().unwrap(),
                    "--seed" => config.seed = value.parse().unwrap(),
                    other => panic!("unknown option: {other}"),
                }
            }
        }
    }
    config
}

fn main() -> ExitCode {
    let config = parse_args();

    let graph = generate_graph(
        config.nodes,
        config.clusters,
        config.degree,
        config.cross,
        config.seed,
    );
    let queries = generate_queries(config.groups, config.sources, graph.node_count, config.seed);

    println!(
        "graph: {} nodes, {} edges, {} query groups ({} sources each)",
        graph.node_count,
        graph.edge_count(),
        config.groups,
        config.sources
    );

    // Phase 1: exact set equality against the reference, group by group.
    let mut processor = BatchProcessor::new(&graph);
    let mut collected = Vec::new();
    let mut reference_fingerprints = Vec::with_capacity(config.groups);
    let verify_started = Instant::now();
    let mut marker = vec![false; graph.node_count as usize];

    for (i, sources) in queries.iter().enumerate() {
        let reference = reference_visited(&graph, sources);
        if config.verify {
            let epoch = (i + 1) as u32;
            let batch_fp = processor.run_group_collect(sources, epoch, &mut collected);

            assert_eq!(
                collected.len(),
                reference.len(),
                "group {i}: visited count mismatch"
            );
            assert_eq!(
                batch_fp,
                Fingerprint::of_nodes(&reference),
                "group {i}: fingerprint mismatch"
            );

            // Defensive exact-membership check so correctness never relies
            // on the collision resistance of the fingerprint hash.
            for &node in &reference {
                marker[node as usize] = true;
            }
            for &node in &collected {
                assert!(marker[node as usize], "group {i}: unexpected node {node}");
            }
            for &node in &reference {
                marker[node as usize] = false;
            }
        }
        reference_fingerprints.push(Fingerprint::of_nodes(&reference));
    }

    let verify_elapsed = verify_started.elapsed();
    let total_visited: u64 = reference_fingerprints.iter().map(|fp| fp.count).sum();
    let avg_visited = total_visited as f64 / config.groups as f64;
    println!(
        "verification: {} ({:.2?})",
        if config.verify {
            format!(
                "{}/{} groups match the reference exactly",
                config.groups, config.groups
            )
        } else {
            "skipped (--no-verify)".to_string()
        },
        verify_elapsed
    );
    println!(
        "reachable set: {:.0} nodes/group on average ({:.1}% of graph)",
        avg_visited,
        100.0 * avg_visited / f64::from(config.nodes)
    );

    // Phase 2: timed runs of the batch processor alone.
    let mut timings = Vec::with_capacity(config.trials);
    for trial in 0..config.trials {
        let base = ((trial * config.groups) + config.groups) as u32;
        let started = Instant::now();
        let fingerprints = processor.run_all(&queries, base);
        let elapsed = started.elapsed();

        assert_eq!(fingerprints.len(), reference_fingerprints.len());
        for (i, (got, expected)) in fingerprints
            .iter()
            .zip(reference_fingerprints.iter())
            .enumerate()
        {
            assert_eq!(got, expected, "group {i}: timed-run mismatch");
        }
        timings.push(elapsed);
        println!("trial {}: {:.2?}", trial + 1, elapsed);
    }

    timings.sort();
    let median = timings[timings.len() / 2];
    let best = timings[0];

    // Phase 3: memory accounting against the adjacency table.
    let adjacency_bytes = graph.adjacency_bytes();
    let scratch_bytes = processor.scratch_bytes();
    let ratio = scratch_bytes as f64 / adjacency_bytes as f64;

    println!(
        "timing: median {:.2?}, best {:.2?} (budget 300ms)",
        median, best
    );
    println!(
        "memory: adjacency {} KiB, scratch {} KiB, ratio {:.3}x (budget 2x)",
        adjacency_bytes / 1024,
        scratch_bytes / 1024,
        ratio
    );

    let mut ok = true;
    if median.as_millis() >= 300 {
        eprintln!("FAIL: median time {:.2?} exceeds 300ms", median);
        ok = false;
    }
    if ratio >= 2.0 {
        eprintln!("FAIL: scratch memory ratio {:.3} exceeds 2x", ratio);
        ok = false;
    }
    if ok {
        println!("PASS: correctness, timing and memory budgets all satisfied");
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

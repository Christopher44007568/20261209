//! Cross-process determinism: two separate OS processes with different worker
//! configurations must emit the same canonical sequence digest.

use std::process::Command;

fn digest(output: &std::process::Output) -> String {
    assert!(
        output.status.success(),
        "randctl failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find(|l| l.contains("digest="))
        .expect("digest line missing");
    let tail = &line[line.find("digest=").unwrap()..];
    tail.split_whitespace().next().unwrap().to_string()
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_randctl"))
        .args(args)
        .output()
        .expect("failed to spawn randctl")
}

#[test]
fn separate_processes_agree_across_worker_configs() {
    let base = [
        "--seed",
        "2026",
        "--epochs",
        "2",
        "--steps",
        "12",
        "--micro",
        "3",
        "--batch",
        "10",
        "--feature-dim",
        "32",
    ];

    let mut args: Vec<&str> = base.to_vec();
    args.extend(["--workers", "1", "--mode", "strided"]);
    let single = digest(&run(&args));

    let mut args: Vec<&str> = base.to_vec();
    args.extend([
        "--workers",
        "8",
        "--mode",
        "block",
        "--reverse-local",
        "--reverse-start",
    ]);
    let eight = digest(&run(&args));

    let mut args: Vec<&str> = base.to_vec();
    args.extend(["--workers", "3", "--mode", "strided"]);
    let three = digest(&run(&args));
    let three_again = digest(&run(&args));

    assert_eq!(single, eight);
    assert_eq!(single, three);
    assert_eq!(three, three_again);
}

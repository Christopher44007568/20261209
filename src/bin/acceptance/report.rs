#[derive(Debug, Clone, Default)]
pub struct AcceptanceReport {
    pub generated_at_unix: u64,
    pub profile: String,
    pub objects: usize,
    pub dimension: usize,
    pub original_vector_bytes: usize,
    pub audit_queries: usize,
    pub timing_queries: usize,
    pub timing_rounds: usize,
    pub top_k: usize,
    pub deleted_objects: usize,
    pub ranking_checks: usize,
    pub pair_comparisons: usize,
    pub ranking_inversions: usize,
    pub affine_order_inversions: usize,
    pub deleted_leakage: usize,
    pub persistence_ok: bool,
    pub summary_bytes: usize,
    pub summary_ratio: f64,
    pub latency_samples: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub slowest_five_percent_worst_ms: f64,
    pub slowest_five_percent_p95_ms: f64,
    pub round_max_ms: Vec<f64>,
    pub failures: Vec<String>,
}

impl AcceptanceReport {
    pub fn requirements_passed(&self) -> bool {
        self.failures.is_empty()
            && self.ranking_inversions == 0
            && self.affine_order_inversions == 0
            && self.deleted_leakage == 0
            && self.persistence_ok
            && self.summary_ratio <= 0.30
            && self.p95_ms < 20.0
    }

    pub fn to_json(&self) -> String {
        let failures = self
            .failures
            .iter()
            .map(|failure| format!("    {}", json_string(failure)))
            .collect::<Vec<_>>()
            .join(",\n");
        let round_max = self
            .round_max_ms
            .iter()
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join(", ");

        format!(
            r#"{{
  "generatedAtUnix": {generated_at},
  "profile": {profile},
  "requirements": {{
    "maxRankingInversions": 0,
    "maxAffineOrderInversions": 0,
    "maxDeletedLeakage": 0,
    "maxSummaryRatio": 0.30,
    "slowestFivePercentP95LimitMs": 20.0
  }},
  "scale": {{
    "objects": {objects},
    "dimension": {dimension},
    "originalVectorBytes": {original_bytes},
    "auditQueries": {audit_queries},
    "timingQueriesPerRound": {timing_queries},
    "timingRounds": {timing_rounds},
    "topK": {top_k},
    "deletedObjects": {deleted_objects}
  }},
  "correctness": {{
    "rankingChecks": {ranking_checks},
    "pairComparisons": {pair_comparisons},
    "rankingInversions": {ranking_inversions},
    "affineOrderInversions": {affine_inversions},
    "deletedLeakage": {deleted_leakage},
    "persistenceOk": {persistence_ok},
    "passed": {correctness_passed},
    "failures": [
{failures}
    ]
  }},
  "summarySize": {{
    "summaryBytes": {summary_bytes},
    "ratioToOriginalVectors": {ratio:.12},
    "limit": 0.30,
    "passed": {size_passed}
  }},
  "latency": {{
    "samples": {latency_samples},
    "p50Ms": {p50:.6},
    "p95Ms": {p95:.6},
    "p99Ms": {p99:.6},
    "maxMs": {max_ms:.6},
    "slowestFivePercentWorstMs": {tail_worst:.6},
    "slowestFivePercentP95Ms": {p95:.6},
    "roundMaxMs": [{round_max}],
    "limitMs": 20.0,
    "p95Passed": {latency_passed},
    "strictMaxDiagnosticPassed": {max_passed}
  }},
  "requirementsPassed": {passed}
}}"#,
            generated_at = self.generated_at_unix,
            profile = json_string(&self.profile),
            objects = self.objects,
            dimension = self.dimension,
            original_bytes = self.original_vector_bytes,
            audit_queries = self.audit_queries,
            timing_queries = self.timing_queries,
            timing_rounds = self.timing_rounds,
            top_k = self.top_k,
            deleted_objects = self.deleted_objects,
            ranking_checks = self.ranking_checks,
            pair_comparisons = self.pair_comparisons,
            ranking_inversions = self.ranking_inversions,
            affine_inversions = self.affine_order_inversions,
            deleted_leakage = self.deleted_leakage,
            persistence_ok = self.persistence_ok,
            correctness_passed = self.ranking_inversions == 0
                && self.affine_order_inversions == 0
                && self.deleted_leakage == 0
                && self.persistence_ok
                && self.failures.is_empty(),
            summary_bytes = self.summary_bytes,
            ratio = self.summary_ratio,
            size_passed = self.summary_ratio <= 0.30,
            latency_samples = self.latency_samples,
            p50 = self.p50_ms,
            p95 = self.p95_ms,
            p99 = self.p99_ms,
            max_ms = self.max_ms,
            tail_worst = self.slowest_five_percent_worst_ms,
            round_max = round_max,
            latency_passed = self.p95_ms < 20.0,
            max_passed = self.max_ms < 20.0,
            passed = self.requirements_passed(),
            failures = failures,
        )
    }
}

pub fn json_string(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 2);
    escaped.push('"');
    for character in value.chars() {
        match character {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            character if character.is_control() => {
                escaped.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => escaped.push(character),
        }
    }
    escaped.push('"');
    escaped
}

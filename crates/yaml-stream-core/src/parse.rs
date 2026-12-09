use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
    time::Instant,
};

use rayon::{
    prelude::{IntoParallelRefIterator, ParallelIterator},
    ThreadPool, ThreadPoolBuilder,
};
use saphyr::{LoadableYamlNode, YamlOwned};

use crate::{
    chunk::{split_document_chunks, DocumentChunk},
    Document, ParseStats, SourceLocation, SourceSpan, StreamError, MAX_ACTIVE_DOCUMENTS,
};

static POOL: OnceLock<Result<ThreadPool, String>> = OnceLock::new();
const TARGET_BATCH_BYTES: usize = 1 << 20;
const MAX_BATCH_DOCUMENTS: usize = 16_384;

#[derive(Clone, Copy, Debug)]
struct DocumentBatch {
    first_chunk: usize,
    end_chunk: usize,
    start_byte: usize,
    end_byte: usize,
    start: SourceLocation,
    end: SourceLocation,
}

impl DocumentBatch {
    fn source<'a>(&self, source: &'a str) -> &'a str {
        &source[self.start_byte..self.end_byte]
    }

    const fn span(&self) -> SourceSpan {
        SourceSpan::new(self.start, self.end)
    }
}

/// Parse a multi-document stream and preserve document order.
///
/// Documents without directives are split at top-level `---` markers and
/// constructed by at most four workers. Streams with directives fall back to
/// the single-state parser.
///
/// # Errors
/// Returns the first stream-ordered YAML error with an absolute location.
pub fn parse_str(source: &str) -> Result<Vec<Document>, StreamError> {
    parse_str_with_stats(source).map(|(documents, _)| documents)
}

/// Parse a stream and return deterministic construction statistics.
///
/// # Errors
/// Returns the first stream-ordered YAML error with an absolute location.
pub fn parse_str_with_stats(source: &str) -> Result<(Vec<Document>, ParseStats), StreamError> {
    let started = Instant::now();
    let chunks = split_document_chunks(source);
    let (documents, workers, active) = match chunks {
        None => (parse_sequential(source)?, 1, 1),
        Some(chunks) => {
            let batches = group_chunks(&chunks);
            if batches.len() <= 1 {
                (
                    parse_batches_inline(source, &chunks, &batches)?,
                    usize::from(!batches.is_empty()),
                    1,
                )
            } else {
                let workers = batches.len().min(MAX_ACTIVE_DOCUMENTS);
                let active = AtomicUsize::new(0);
                let high_water = AtomicUsize::new(0);
                let parsed =
                    parse_batches_parallel(source, &chunks, &batches, &active, &high_water);
                (
                    flatten_results(parsed)?,
                    workers,
                    high_water.load(Ordering::SeqCst),
                )
            }
        }
    };

    let stats = ParseStats {
        documents: documents.len(),
        input_bytes: source.len(),
        workers,
        max_active_documents: active,
        elapsed: started.elapsed(),
    };
    Ok((documents, stats))
}

fn group_chunks(chunks: &[DocumentChunk]) -> Vec<DocumentBatch> {
    let mut batches = Vec::new();
    let mut first = 0usize;
    for end in 1..=chunks.len() {
        let bytes = chunks[end - 1].end_byte - chunks[first.min(chunks.len() - 1)].start_byte;
        let count = end - first;
        if bytes >= TARGET_BATCH_BYTES || count >= MAX_BATCH_DOCUMENTS || end == chunks.len() {
            batches.push(DocumentBatch {
                first_chunk: first,
                end_chunk: end,
                start_byte: chunks[first].start_byte,
                end_byte: chunks[end - 1].end_byte,
                start: chunks[first].start,
                end: chunks[end - 1].end,
            });
            first = end;
        }
    }
    batches
}

fn parse_batches_parallel(
    source: &str,
    chunks: &[DocumentChunk],
    batches: &[DocumentBatch],
    active: &AtomicUsize,
    high_water: &AtomicUsize,
) -> Vec<Result<Vec<Document>, StreamError>> {
    let Some(pool) = get_pool() else {
        return batches
            .iter()
            .map(|batch| parse_batch(source, chunks, batch))
            .collect();
    };

    pool.install(|| {
        batches
            .par_iter()
            .map(|batch| {
                let _guard = ActiveGuard::new(active, high_water);
                parse_batch(source, chunks, batch)
            })
            .collect()
    })
}

fn parse_batches_inline(
    source: &str,
    chunks: &[DocumentChunk],
    batches: &[DocumentBatch],
) -> Result<Vec<Document>, StreamError> {
    let mut documents = Vec::new();
    for batch in batches {
        for mut document in parse_batch(source, chunks, batch)? {
            document.index = documents.len();
            documents.push(document);
        }
    }
    Ok(documents)
}

fn parse_batch(
    source: &str,
    chunks: &[DocumentChunk],
    batch: &DocumentBatch,
) -> Result<Vec<Document>, StreamError> {
    let roots = YamlOwned::load_from_str(batch.source(source)).map_err(|error| {
        let location = SourceLocation::from_marker(*error.marker()).offset(batch.start);
        let chunk_index = chunks[batch.first_chunk..batch.end_chunk]
            .iter()
            .rev()
            .find(|chunk| chunk.start.line <= location.line)
            .map_or_else(|| chunks[batch.first_chunk].index, |chunk| chunk.index);
        StreamError::new(chunk_index, location, error.info())
    })?;

    let chunk_count = batch.end_chunk - batch.first_chunk;
    let mut documents = Vec::with_capacity(roots.len());
    for (offset, root) in roots.into_iter().enumerate() {
        let span = if offset < chunk_count {
            chunks[batch.first_chunk + offset].span()
        } else {
            batch.span()
        };
        documents.push(Document {
            index: batch.first_chunk + offset,
            span,
            root,
        });
    }
    Ok(documents)
}

fn flatten_results(
    parsed: Vec<Result<Vec<Document>, StreamError>>,
) -> Result<Vec<Document>, StreamError> {
    let mut documents = Vec::new();
    for result in parsed {
        for mut document in result? {
            document.index = documents.len();
            documents.push(document);
        }
    }
    Ok(documents)
}

fn parse_sequential(source: &str) -> Result<Vec<Document>, StreamError> {
    let end = SourceLocation::new(
        source.lines().count().saturating_add(1),
        1,
        source.chars().count(),
    );
    let roots = YamlOwned::load_from_str(source).map_err(|error| {
        let document = document_index_at(source, error.marker().line());
        StreamError::from_scan(document, SourceLocation::new(1, 1, 0), &error)
    })?;
    let span = crate::SourceSpan::new(SourceLocation::new(1, 1, 0), end);
    Ok(roots
        .into_iter()
        .enumerate()
        .map(|(index, root)| Document { index, span, root })
        .collect())
}

fn document_index_at(source: &str, error_line: usize) -> usize {
    let mut index = 0usize;
    let mut saw_content = false;
    for (line_index, line) in source.lines().enumerate() {
        if line_index + 1 >= error_line {
            break;
        }
        let plain = line.strip_prefix('\u{feff}').unwrap_or(line);
        if let Some(rest) = plain.strip_prefix("---") {
            if rest.is_empty() || rest.starts_with([' ', '\t']) {
                index += usize::from(saw_content);
                saw_content = true;
                continue;
            }
        }
        let trimmed = plain.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') && trimmed != "..." {
            saw_content = true;
        }
    }
    index
}

fn get_pool() -> Option<&'static ThreadPool> {
    POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .num_threads(MAX_ACTIVE_DOCUMENTS)
            .thread_name(|index| format!("yaml-stream-{index}"))
            .build()
            .map_err(|error| error.to_string())
    })
    .as_ref()
    .ok()
}

struct ActiveGuard<'a> {
    active: &'a AtomicUsize,
}

impl<'a> ActiveGuard<'a> {
    fn new(active: &'a AtomicUsize, high_water: &'a AtomicUsize) -> Self {
        let now = active.fetch_add(1, Ordering::SeqCst) + 1;
        high_water.fetch_max(now, Ordering::SeqCst);
        Self { active }
    }
}

impl Drop for ActiveGuard<'_> {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_chunk_error_is_offset() {
        let source = "---\na: 1\n---\nb:\n  c: 1\n   d: 2\n";
        let error = parse_str(source).unwrap_err();
        assert_eq!(error.document(), 1);
        assert_eq!(error.location().line, 6);
    }
}

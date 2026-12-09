use crate::{SourceLocation, SourceSpan};

/// A source slice that contains one or more consecutive YAML documents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentChunk {
    /// Zero-based ordinal of the first document in this chunk.
    pub index: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub start: SourceLocation,
    pub end: SourceLocation,
}

impl DocumentChunk {
    #[must_use]
    pub fn source<'a>(&self, source: &'a str) -> &'a str {
        &source[self.start_byte..self.end_byte]
    }

    #[must_use]
    pub const fn span(&self) -> SourceSpan {
        SourceSpan::new(self.start, self.end)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ScanState {
    quote: Quote,
    escaped: bool,
    flow_depth: usize,
    block_indent: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Quote {
    #[default]
    None,
    Single,
    Double,
}

#[derive(Clone, Copy, Debug)]
struct ChunkStart {
    byte: usize,
    char_index: usize,
    line: usize,
}

/// Find top-level document boundaries without changing YAML semantics.
///
/// `None` means the stream uses directives that need the sequential parser.
/// The scanner is deliberately conservative: it may merge documents, but it
/// never splits inside a quoted scalar or flow collection.
#[must_use]
pub fn split_document_chunks(source: &str) -> Option<Vec<DocumentChunk>> {
    if source.is_empty() {
        return Some(Vec::new());
    }

    let mut state = ScanState::default();
    let mut chunks = Vec::new();
    let mut current: Option<ChunkStart> = None;
    let mut byte = 0usize;
    let mut chars = 0usize;
    let mut line_no = 1usize;

    for raw_line in source.split_inclusive('\n') {
        let content = raw_line.strip_suffix('\n').unwrap_or(raw_line);
        let content = content.strip_suffix('\r').unwrap_or(content);

        if let Some(indent) = state.block_indent {
            if content.trim().is_empty() {
                advance(raw_line, &mut byte, &mut chars, &mut line_no);
                continue;
            }
            if leading_spaces(content) < indent {
                state.block_indent = None;
            } else {
                advance(raw_line, &mut byte, &mut chars, &mut line_no);
                continue;
            }
        }

        if state.quote == Quote::None && state.flow_depth == 0 {
            let plain = content.strip_prefix('\u{feff}').unwrap_or(content);
            if plain.starts_with('%') {
                return None;
            }
            if is_document_marker(plain) {
                if let Some(start) = current.take() {
                    chunks.push(make_chunk(start, byte, chars, line_no, chunks.len()));
                }
                current = Some(ChunkStart {
                    byte,
                    char_index: chars,
                    line: line_no,
                });
            } else if current.is_none() && has_document_content(plain) {
                current = Some(ChunkStart {
                    byte: 0,
                    char_index: 0,
                    line: 1,
                });
            }
        }

        state.block_indent = scan_line(content, &mut state);
        advance(raw_line, &mut byte, &mut chars, &mut line_no);
    }

    if let Some(start) = current {
        chunks.push(make_chunk(
            start,
            source.len(),
            source.chars().count(),
            line_no,
            chunks.len(),
        ));
    }
    Some(chunks)
}

fn make_chunk(
    start: ChunkStart,
    end_byte: usize,
    end_char: usize,
    end_line: usize,
    index: usize,
) -> DocumentChunk {
    DocumentChunk {
        index,
        start_byte: start.byte,
        end_byte,
        start: SourceLocation::new(start.line, 1, start.char_index),
        end: SourceLocation::new(end_line, 1, end_char),
    }
}

fn advance(raw_line: &str, byte: &mut usize, chars: &mut usize, line: &mut usize) {
    *byte += raw_line.len();
    *chars += raw_line.chars().count();
    *line += 1;
}

fn is_document_marker(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("---") else {
        return false;
    };
    rest.is_empty() || rest.starts_with([' ', '\t'])
}

fn has_document_content(line: &str) -> bool {
    let trimmed = line.trim();
    !trimmed.is_empty() && !trimmed.starts_with('#') && trimmed != "..."
}

fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|byte| *byte == b' ').count()
}

fn char_can_start_node(previous: char) -> bool {
    previous == '\0'
        || previous.is_whitespace()
        || matches!(previous, ':' | '-' | '[' | '{' | ',' | '?' | '!')
}

fn scan_line(line: &str, state: &mut ScanState) -> Option<usize> {
    let mut previous = '\0';
    let mut comment_at = line.len();
    let mut block_indicator: Option<(usize, char)> = None;
    let mut iter = line.char_indices().peekable();

    while let Some((index, ch)) = iter.next() {
        match state.quote {
            Quote::Single => {
                if ch == '\'' {
                    if iter.peek().is_some_and(|(_, next)| *next == '\'') {
                        iter.next();
                    } else {
                        state.quote = Quote::None;
                    }
                }
            }
            Quote::Double => {
                if state.escaped {
                    state.escaped = false;
                } else if ch == '\\' {
                    state.escaped = true;
                } else if ch == '"' {
                    state.quote = Quote::None;
                }
            }
            Quote::None => {
                if ch == '#' && (index == 0 || previous.is_whitespace()) {
                    comment_at = index;
                    break;
                }
                if ch == '\'' && char_can_start_node(previous) {
                    state.quote = Quote::Single;
                } else if ch == '"' && char_can_start_node(previous) {
                    state.quote = Quote::Double;
                } else if matches!(ch, '[' | '{') && char_can_start_node(previous) {
                    state.flow_depth += 1;
                } else if matches!(ch, ']' | '}') {
                    state.flow_depth = state.flow_depth.saturating_sub(1);
                } else if matches!(ch, '|' | '>') {
                    block_indicator = Some((index, ch));
                }
            }
        }
        if !ch.is_whitespace() {
            previous = ch;
        }
    }

    if state.quote == Quote::Double {
        state.escaped = false;
    }
    if state.quote != Quote::None || state.flow_depth != 0 {
        return None;
    }

    let (indicator_at, _) = block_indicator?;
    let before = line[..indicator_at].chars().next_back().unwrap_or('\0');
    if !before.is_whitespace() && !matches!(before, ':' | '-' | '\0') {
        return None;
    }
    let suffix = line[indicator_at + 1..comment_at].trim();
    if !suffix
        .chars()
        .all(|ch| matches!(ch, '+' | '-' | '1'..='9' | '0'))
    {
        return None;
    }
    let explicit = suffix.chars().find_map(|ch| ch.to_digit(10)).unwrap_or(0) as usize;
    let indent = leading_spaces(line) + explicit.max(1);
    Some(indent)
}

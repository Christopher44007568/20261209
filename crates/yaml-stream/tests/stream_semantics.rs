use std::io::Cursor;

use yaml_stream::{
    parse_str, parse_str_with_stats, split_document_chunks, DocumentStream, MAX_ACTIVE_DOCUMENTS,
};

fn string_at<'a>(document: &'a yaml_stream::Document, key: &str) -> &'a str {
    document
        .root
        .as_mapping_get(key)
        .and_then(|node| node.as_str())
        .unwrap()
}

fn integer_at(document: &yaml_stream::Document, key: &str) -> i64 {
    document
        .root
        .as_mapping_get(key)
        .and_then(|node| node.as_integer())
        .unwrap()
}

#[test]
fn empty_and_comment_only_streams_have_no_documents() {
    assert!(parse_str("").unwrap().is_empty());
    assert!(parse_str("# only a comment\n").unwrap().is_empty());
    assert!(parse_str(" \n\t\n").unwrap().is_empty());
}

#[test]
fn implicit_and_explicit_separators_preserve_order() {
    let source = "first: 1\n---\nsecond: 2\n...\n---\nthird: 3\n";
    let documents = parse_str(source).unwrap();
    assert_eq!(documents.len(), 3);
    assert_eq!(integer_at(&documents[0], "first"), 1);
    assert_eq!(integer_at(&documents[1], "second"), 2);
    assert_eq!(integer_at(&documents[2], "third"), 3);
    assert_eq!(documents[1].span.start.line, 2);
    assert_eq!(documents[2].span.start.line, 5);
}

#[test]
fn empty_explicit_documents_are_counted() {
    let documents = parse_str("---\n---\nvalue: yes\n---\n").unwrap();
    assert_eq!(documents.len(), 3);
    assert!(documents[0].root.is_null());
    assert_eq!(string_at(&documents[1], "value"), "yes");
    assert!(documents[2].root.is_null());
}

#[test]
fn directives_use_the_sequential_fallback() {
    let source = "%YAML 1.2\n---\na: 1\n...\n%YAML 1.2\n---\nb: 2\n";
    let documents = parse_str(source).unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(
        documents[0].root.as_mapping_get("a").unwrap().as_integer(),
        Some(1)
    );
    assert_eq!(
        documents[1].root.as_mapping_get("b").unwrap().as_integer(),
        Some(2)
    );
}

#[test]
fn anchors_and_aliases_resolve_to_equal_content() {
    let source = "---\nbase: &base\n  x: 1\n  y: two\ncopy: *base\n";
    let documents = parse_str(source).unwrap();
    assert_eq!(documents.len(), 1);
    let base = documents[0].root.as_mapping_get("base").unwrap();
    let copy = documents[0].root.as_mapping_get("copy").unwrap();
    assert_eq!(base, copy);
    assert_eq!(copy.as_mapping_get("x").unwrap().as_integer(), Some(1));
}

#[test]
fn anchors_are_document_local() {
    let source = "---\na: &x 1\nv: *x\n---\nv: *x\n";
    let error = parse_str(source).unwrap_err();
    assert_eq!(error.document(), 1);
    assert_eq!(error.location().line, 5);
    assert!(error.message().contains("anchor"));
}

#[test]
fn anchor_names_can_be_reused_in_later_documents() {
    let source = "---\na: &x\n  value: 1\ncopy: *x\n---\na: &x\n  value: 2\ncopy: *x\n";
    let documents = parse_str(source).unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(
        documents[0]
            .root
            .as_mapping_get("copy")
            .unwrap()
            .as_mapping_get("value")
            .unwrap()
            .as_integer(),
        Some(1)
    );
    assert_eq!(
        documents[1]
            .root
            .as_mapping_get("copy")
            .unwrap()
            .as_mapping_get("value")
            .unwrap()
            .as_integer(),
        Some(2)
    );
}

#[test]
fn later_anchor_definition_overrides_the_earlier_one() {
    let source = "---\nfirst: &x 1\nsecond: &x 2\ncopy: *x\n";
    let documents = parse_str(source).unwrap();
    assert_eq!(documents.len(), 1);
    assert_eq!(
        documents[0]
            .root
            .as_mapping_get("copy")
            .unwrap()
            .as_integer(),
        Some(2)
    );
}

#[test]
fn duplicate_keys_report_the_second_key() {
    let source = "---\na: 1\na: 2\n";
    let error = parse_str(source).unwrap_err();
    assert_eq!(error.document(), 0);
    assert_eq!(error.location().line, 3);
    assert!(error.message().contains("duplicated key"));
}

#[test]
fn indentation_errors_keep_absolute_columns() {
    let source = "---\na: 1\n---\nroot:\n  child: 1\n   grandchild: 2\n";
    let error = parse_str(source).unwrap_err();
    assert_eq!(error.document(), 1);
    assert_eq!(error.location().line, 6);
    assert_eq!(error.location().column, 14);
}

#[test]
fn block_scalar_markers_are_not_document_boundaries() {
    let source = "---\ntext: |\n  first\n  ---\n  last\n---\nnext: ok\n";
    let chunks = split_document_chunks(source).unwrap();
    assert_eq!(chunks.len(), 2);
    let documents = parse_str(source).unwrap();
    assert_eq!(documents.len(), 2);
    assert!(string_at(&documents[0], "text").contains("---"));
    assert_eq!(string_at(&documents[1], "next"), "ok");
}

#[test]
fn multiline_flow_collections_do_not_create_false_boundaries() {
    let source = "---\nitems: [\n  one,\n  two\n]\n---\nnext: ok\n";
    let chunks = split_document_chunks(source).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(parse_str(source).unwrap().len(), 2);
}

#[test]
fn reader_api_and_iterator_expose_all_documents() {
    let stream = DocumentStream::from_reader(Cursor::new("a: 1\n---\nb: 2\n")).unwrap();
    let documents: Vec<_> = stream.collect();
    assert_eq!(documents.len(), 2);
    assert_eq!(integer_at(&documents[0], "a"), 1);
    assert_eq!(integer_at(&documents[1], "b"), 2);
}

#[test]
fn parallel_batches_are_ordered_and_bounded() {
    let mut source = String::new();
    for index in 0..50 {
        source.push_str("---\nid: ");
        source.push_str(&index.to_string());
        source.push('\n');
    }
    let (documents, stats) = parse_str_with_stats(&source).unwrap();
    assert_eq!(documents.len(), 50);
    for (index, document) in documents.iter().enumerate() {
        assert_eq!(document.index, index);
        assert_eq!(
            document.root.as_mapping_get("id").unwrap().as_integer(),
            Some(index as i64)
        );
    }
    assert!(stats.max_active_documents <= MAX_ACTIVE_DOCUMENTS);
}

#[test]
fn later_batch_errors_have_absolute_locations() {
    let mut source = String::from("---\n");
    source.push_str("payload: |\n");
    source.push_str("  ");
    source.push_str(&"x".repeat(1_100_000));
    source.push('\n');
    let bad_line = source.lines().count() + 1;
    source.push_str("---\nroot:\n  child: 1\n   grandchild: 2\n");

    let first = parse_str(&source).unwrap_err();
    let second = parse_str(&source).unwrap_err();
    assert_eq!(first.document(), 1);
    assert_eq!(first.location().line, bad_line + 3);
    assert_eq!(first.location(), second.location());
    assert_eq!(first.message(), second.message());
}

#[test]
fn unicode_prefixes_do_not_shift_absolute_locations() {
    let source = "---\ntitle: 你好\n---\n错误:\n  ok: 1\n   bad: 2\n";
    let error = parse_str(source).unwrap_err();
    assert_eq!(error.document(), 1);
    assert_eq!(error.location().line, 6);
}

#[test]
fn repeated_parses_are_content_stable() {
    let source = "---\nz: 1\nlist: [a, b, c]\nmap: {x: 1, y: 2}\n---\nvalue: stable\n";
    let first = parse_str(source).unwrap();
    let second = parse_str(source).unwrap();
    assert_eq!(first.len(), second.len());
    for (left, right) in first.iter().zip(second.iter()) {
        assert_eq!(left.index, right.index);
        assert_eq!(left.span, right.span);
        assert_eq!(left.root, right.root);
    }
}

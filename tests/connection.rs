use std::io::Cursor;

use resp3_stream::{Connection, ValueKind};

#[test]
fn connection_reads_messages_across_one_byte_reads_and_recovers() {
    let parts: [&[u8]; 4] = [
        b"*2\r\n$3\r\nfoo\r\n$3\r\nbar\r\n".as_slice(),
        b"Xbad\r\n".as_slice(),
        b">2\r\n$4\r\npush\r\n:9\r\n".as_slice(),
        b"+done\r\n".as_slice(),
    ];
    let stream = parts.concat();
    let reader = Cursor::new(stream);
    let mut connection = Connection::with_options(reader, Default::default(), 1);

    let mut messages = Vec::new();
    let mut errors = Vec::new();
    loop {
        match connection.next_result().unwrap() {
            Some(Ok(message)) => messages.push(message),
            Some(Err(error)) => errors.push(error),
            None => break,
        }
    }

    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].offset, 22);
    assert!(matches!(
        errors[0].kind,
        resp3_stream::ErrorKind::InvalidMarker { byte: b'X' }
    ));

    assert_eq!(messages.len(), 3);
    assert_eq!(
        messages[0].value.kind,
        ValueKind::Array(vec![
            resp3_stream::Value::bulk(b"foo"),
            resp3_stream::Value::bulk(b"bar")
        ])
    );
    assert!(messages[1].is_push());
    assert_eq!(
        messages[1].value.kind,
        ValueKind::Push(vec![
            resp3_stream::Value::bulk(b"push"),
            resp3_stream::Value::integer(9)
        ])
    );
    assert_eq!(
        messages[2].value.kind,
        ValueKind::SimpleString(b"done".to_vec())
    );
}

#[test]
fn connection_reports_truncated_stream_as_terminal_error_event() {
    let mut connection = Connection::new(Cursor::new(b"*2\r\n:1\r\n".to_vec()));
    let mut saw_truncation = false;
    let mut message_count = 0;
    loop {
        match connection.next_result().unwrap() {
            Some(Ok(_)) => message_count += 1,
            Some(Err(error)) => {
                assert!(matches!(
                    error.kind,
                    resp3_stream::ErrorKind::Truncated { .. }
                ));
                saw_truncation = true;
            }
            None => break,
        }
    }
    assert!(saw_truncation);
    assert_eq!(message_count, 0);
}

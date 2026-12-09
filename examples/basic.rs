use resp3_stream::{Event, Parser};

fn main() {
    let stream = [
        b"|1\r\n$5\r\nowner\r\n$5\r\nredis\r\n".as_slice(),
        b"*3\r\n$3\r\nSET\r\n$3\r\nkey\r\n$5\r\nvalue\r\n".as_slice(),
        b">1\r\n$6\r\nnotify\r\n".as_slice(),
        b"bad-frame\r\n",
        b"+recovered\r\n",
    ]
    .concat();

    let mut parser = Parser::new();
    let mut delivered = 0;

    for chunk in stream.chunks(7) {
        let report = parser.feed(chunk);
        for event in report.events {
            match event {
                Event::Message(message) => {
                    delivered += 1;
                    println!(
                        "message #{delivered} [{:?}..{:?}] {}",
                        message.start_offset, message.end_offset, message.value.kind
                    );
                    for attribute in &message.value.attributes {
                        println!(
                            "  attribute: {:?} = {:?}",
                            attribute.key.kind, attribute.value.kind
                        );
                    }
                }
                Event::Error(error) => {
                    eprintln!("recovered from {error}");
                }
            }
        }
    }

    parser
        .finish()
        .expect("example stream is complete after recovery");
    println!("delivered {delivered} complete messages");
}

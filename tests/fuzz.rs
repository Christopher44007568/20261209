use resp3_stream::{Event, Parser};

struct Rng {
    state: u32,
}

impl Rng {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state
    }

    fn range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            0
        } else {
            (self.next_u32() as usize) % upper
        }
    }
}

fn run_chunks(data: &[u8], rng: &mut Rng) {
    let mut parser = Parser::new();
    let mut position = 0;
    let mut message_count = 0;
    while position < data.len() {
        let max_chunk = 1 + rng.range(37);
        let end = (position + max_chunk).min(data.len());
        let report = parser.feed(&data[position..end]);
        for event in report.events {
            match event {
                Event::Message(message) => {
                    assert!(message.end_offset >= message.start_offset);
                    assert!(message.end_offset as usize <= data.len());
                    message_count += 1;
                }
                Event::Error(error) => {
                    assert!(error.offset as usize <= data.len());
                    assert!(error.frame_start as usize <= data.len());
                }
            }
        }
        position = end;
    }
    let _ = parser.finish();
    assert!(message_count <= data.len());
}

#[test]
fn random_byte_streams_never_panic_and_keep_offsets_valid() {
    let mut rng = Rng::new(0x5EED_0066);
    for _ in 0..3000 {
        let length = rng.range(257);
        let data: Vec<u8> = (0..length).map(|_| (rng.next_u32() % 256) as u8).collect();
        run_chunks(&data, &mut rng);
    }
}

#[test]
fn mutated_valid_streams_remain_recoverable() {
    let valid = b"*3\r\n$3\r\nfoo\r\n$3\r\nbar\r\n>2\r\n$4\r\npush\r\n:1\r\n";
    let mut rng = Rng::new(0x0066_5EED);
    for case in 0..2000 {
        let mut data = valid.to_vec();
        let mutations = 1 + rng.range(5);
        for _ in 0..mutations {
            let kind = rng.range(3);
            let position = rng.range(data.len());
            match kind {
                0 => data[position] = (rng.next_u32() % 256) as u8,
                1 => {
                    data.insert(position, (rng.next_u32() % 256) as u8);
                }
                _ => {
                    if position < data.len() {
                        data.remove(position);
                    }
                }
            }
        }
        run_chunks(&data, &mut rng);
        if case % 100 == 0 {
            let mut parser = Parser::new();
            let report = parser.feed(&data);
            let _ = parser.finish();
            assert!(report.events.len() <= data.len() + 1);
        }
    }
}

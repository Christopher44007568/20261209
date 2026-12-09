//! An independent, deliberately simple whole-buffer JSON parser used as a
//! correctness oracle. It shares no code with the streaming parser.

use jsonstream::Event;

pub fn reference_parse(input: &[u8]) -> Result<Vec<Event>, String> {
    let mut p = Ref {
        s: input,
        i: 0,
        events: Vec::new(),
    };
    loop {
        p.skip_ws();
        if p.i == p.s.len() {
            break;
        }
        p.value()?;
    }
    Ok(p.events)
}

struct Ref<'a> {
    s: &'a [u8],
    i: usize,
    events: Vec<Event>,
}

impl<'a> Ref<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Result<u8, String> {
        self.s.get(self.i).copied().ok_or_else(|| "eof".to_string())
    }

    fn expect(&mut self, b: u8) -> Result<(), String> {
        if self.peek()? == b {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", b as char, self.i))
        }
    }

    fn value(&mut self) -> Result<(), String> {
        self.skip_ws();
        match self.peek()? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => {
                let s = self.string()?;
                self.events.push(Event::Str(s));
                Ok(())
            }
            b't' => self.keyword(b"true", Event::Bool(true)),
            b'f' => self.keyword(b"false", Event::Bool(false)),
            b'n' => self.keyword(b"null", Event::Null),
            b'-' | b'0'..=b'9' => self.number(),
            b => Err(format!("unexpected byte {:?} at {}", b as char, self.i)),
        }
    }

    fn object(&mut self) -> Result<(), String> {
        self.i += 1;
        self.events.push(Event::StartObject);
        self.skip_ws();
        if self.peek()? == b'}' {
            self.i += 1;
            self.events.push(Event::EndObject);
            return Ok(());
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.events.push(Event::Key(key));
            self.skip_ws();
            self.expect(b':')?;
            self.value()?;
            self.skip_ws();
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    self.events.push(Event::EndObject);
                    return Ok(());
                }
                b => {
                    return Err(format!(
                        "unexpected {:?} in object at {}",
                        b as char, self.i
                    ));
                }
            }
        }
    }

    fn array(&mut self) -> Result<(), String> {
        self.i += 1;
        self.events.push(Event::StartArray);
        self.skip_ws();
        if self.peek()? == b']' {
            self.i += 1;
            self.events.push(Event::EndArray);
            return Ok(());
        }
        loop {
            self.value()?;
            self.skip_ws();
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    self.events.push(Event::EndArray);
                    return Ok(());
                }
                b => return Err(format!("unexpected {:?} in array at {}", b as char, self.i)),
            }
        }
    }

    fn keyword(&mut self, lit: &[u8], ev: Event) -> Result<(), String> {
        if self.s[self.i..].starts_with(lit) {
            self.i += lit.len();
            self.events.push(ev);
            Ok(())
        } else {
            Err(format!("bad keyword at {}", self.i))
        }
    }

    fn number(&mut self) -> Result<(), String> {
        let start = self.i;
        if self.peek()? == b'-' {
            self.i += 1;
        }
        match self.peek()? {
            b'0' => self.i += 1,
            b'1'..=b'9' => {
                while self.peek().unwrap_or(0).is_ascii_digit() {
                    self.i += 1;
                }
            }
            _ => return Err(format!("bad number at {}", start)),
        }
        if self.peek().unwrap_or(0) == b'.' {
            self.i += 1;
            if !self.peek().unwrap_or(0).is_ascii_digit() {
                return Err(format!("bad fraction at {}", start));
            }
            while self.peek().unwrap_or(0).is_ascii_digit() {
                self.i += 1;
            }
        }
        if matches!(self.peek().unwrap_or(0), b'e' | b'E') {
            self.i += 1;
            if matches!(self.peek().unwrap_or(0), b'+' | b'-') {
                self.i += 1;
            }
            if !self.peek().unwrap_or(0).is_ascii_digit() {
                return Err(format!("bad exponent at {}", start));
            }
            while self.peek().unwrap_or(0).is_ascii_digit() {
                self.i += 1;
            }
        }
        let raw = std::str::from_utf8(&self.s[start..self.i])
            .unwrap()
            .to_string();
        self.events.push(Event::Number(raw));
        Ok(())
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let b = self.peek()?;
            match b {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.i += 1;
                    match self.peek()? {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            self.i += 1;
                            let hi = self.hex4()?;
                            let c = if (0xD800..0xDC00).contains(&hi) {
                                self.expect(b'\\')?;
                                self.expect(b'u')?;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err("lone surrogate".into());
                                }
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return Err("lone surrogate".into());
                            } else {
                                hi
                            };
                            out.push(char::from_u32(c).ok_or("bad scalar")?);
                            continue;
                        }
                        e => return Err(format!("bad escape {:?} at {}", e as char, self.i)),
                    }
                    self.i += 1;
                }
                0x00..=0x1F => return Err(format!("control char at {}", self.i)),
                _ => {
                    let rest = std::str::from_utf8(&self.s[self.i..])
                        .map_err(|e| format!("bad utf8 at {}: {}", self.i, e))?;
                    let ch = rest.chars().next().ok_or("eof")?;
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.s.len() {
            return Err("eof in unicode escape".into());
        }
        let hex = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|_| "bad hex")?;
        let v = u32::from_str_radix(hex, 16).map_err(|_| "bad hex")?;
        self.i += 4;
        Ok(v)
    }
}

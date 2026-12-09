/// A single decoded token. Borrowed data (`&'a [u8]` / `&'a str`) points into
/// the caller-supplied input buffer; the decoder itself retains nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum Event<'a> {
    /// Unsigned integer (major type 0).
    Uint(u64),
    /// Negative integer (major type 1); the value is `-1 - n`.
    Nint(u64),
    /// Definite-length byte string (major type 2).
    Bytes(&'a [u8]),
    /// Start of an indefinite-length byte string; followed by zero or more
    /// `BytesChunk` events and a `ContainerEnd`.
    BytesStartIndef,
    /// One chunk of an indefinite-length byte string.
    BytesChunk(&'a [u8]),
    /// Definite-length text string (major type 3), validated UTF-8.
    Text(&'a str),
    /// Start of an indefinite-length text string; followed by zero or more
    /// `TextChunk` events and a `ContainerEnd`.
    TextStartIndef,
    /// One chunk of an indefinite-length text string.
    TextChunk(&'a str),
    /// Start of a definite-length array with the given item count.
    ArrayStart(u64),
    /// Start of an indefinite-length array, closed by `ContainerEnd`.
    ArrayStartIndef,
    /// Start of a definite-length map with the given pair count.
    MapStart(u64),
    /// Start of an indefinite-length map, closed by `ContainerEnd`.
    MapStartIndef,
    /// Closes the innermost open container (definite or indefinite).
    ContainerEnd,
    /// Semantic tag (major type 6) applied to the following item.
    Tag(u64),
    /// Simple value (major type 7, additional info < 24 or one-byte form).
    Simple(u8),
    Bool(bool),
    Null,
    Undefined,
    /// 16-bit half-precision float, widened to `f32`.
    Float16(f32),
    Float32(f32),
    Float64(f64),
}

impl Event<'_> {
    /// True for events that open a container or string-chunk sequence.
    pub fn is_container_start(&self) -> bool {
        matches!(
            self,
            Event::ArrayStart(_)
                | Event::MapStart(_)
                | Event::ArrayStartIndef
                | Event::MapStartIndef
                | Event::BytesStartIndef
                | Event::TextStartIndef
        )
    }
}

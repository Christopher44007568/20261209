use crate::error::{Result, SummaryError};
use crate::vector::VectorTable;

pub const BLOCK_SIZE: usize = 32;
pub const MAGIC: &[u8; 4] = b"NDS1";
pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct BlockSummary {
    pub start: u32,
    pub count: u32,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
}

impl BlockSummary {
    pub fn len(&self) -> usize {
        self.count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn lower_bound_squared(&self, query: &[f32]) -> f64 {
        let mut lower_bound = 0.0_f64;
        for (coordinate, query_value) in query.iter().enumerate() {
            let minimum = self.min[coordinate] as f64;
            let maximum = self.max[coordinate] as f64;
            let query_value = *query_value as f64;
            let delta = if query_value < minimum {
                minimum - query_value
            } else if query_value > maximum {
                query_value - maximum
            } else {
                0.0
            };
            lower_bound += delta * delta;
        }
        lower_bound
    }

    pub fn transform_affine(&mut self, scale: f32, translation: &[f32]) {
        for coordinate in 0..self.min.len() {
            let old_min = self.min[coordinate];
            let old_max = self.max[coordinate];
            let shift = translation[coordinate];
            if scale >= 0.0 {
                self.min[coordinate] = old_min * scale + shift;
                self.max[coordinate] = old_max * scale + shift;
            } else {
                self.min[coordinate] = old_max * scale + shift;
                self.max[coordinate] = old_min * scale + shift;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DistanceSummary {
    dimension: u32,
    block_size: u32,
    object_count: u32,
    live_count: u64,
    deleted: Vec<u64>,
    blocks: Vec<BlockSummary>,
}

impl DistanceSummary {
    pub fn build(table: &VectorTable) -> Self {
        let dimension = table.dimension();
        let object_count = table.len();
        let deleted_words = (object_count as usize).div_ceil(64);
        let mut summary = Self {
            dimension: dimension as u32,
            block_size: BLOCK_SIZE as u32,
            object_count,
            live_count: object_count as u64,
            deleted: vec![0; deleted_words],
            blocks: Vec::new(),
        };

        for start in (0..object_count as usize).step_by(BLOCK_SIZE) {
            let end = (start + BLOCK_SIZE).min(object_count as usize);
            let mut minimum = vec![f32::INFINITY; dimension];
            let mut maximum = vec![f32::NEG_INFINITY; dimension];
            for id in start..end {
                let vector = table
                    .vector(id as u32)
                    .expect("built table contains every id");
                for coordinate in 0..dimension {
                    let value = vector[coordinate];
                    minimum[coordinate] = minimum[coordinate].min(value);
                    maximum[coordinate] = maximum[coordinate].max(value);
                }
            }
            summary.blocks.push(BlockSummary {
                start: start as u32,
                count: (end - start) as u32,
                min: minimum,
                max: maximum,
            });
        }
        summary
    }

    pub fn dimension(&self) -> usize {
        self.dimension as usize
    }

    pub fn object_count(&self) -> u32 {
        self.object_count
    }

    pub fn live_count(&self) -> u64 {
        self.live_count
    }

    pub fn blocks(&self) -> &[BlockSummary] {
        &self.blocks
    }

    pub fn is_deleted(&self, id: u32) -> bool {
        let word = id as usize / 64;
        let bit = id % 64;
        self.deleted
            .get(word)
            .is_some_and(|word_bits| (word_bits >> bit) & 1 == 1)
    }

    pub fn delete(&mut self, id: u32) -> bool {
        if id >= self.object_count || self.is_deleted(id) {
            return false;
        }
        let word = id as usize / 64;
        let bit = id % 64;
        self.deleted[word] |= 1_u64 << bit;
        self.live_count -= 1;
        true
    }

    pub fn add_vector(&mut self, id: u32, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimension as usize {
            return Err(SummaryError::InvalidLength(format!(
                "summary expects {} coordinates, got {}",
                self.dimension,
                vector.len()
            )));
        }
        let required_words = (id as usize + 64) / 64;
        if self.deleted.len() < required_words {
            self.deleted.resize(required_words, 0);
        }
        self.object_count = self.object_count.max(id + 1);
        self.live_count += 1;

        let extends_last = self
            .blocks
            .last()
            .is_some_and(|block| !(block.count as usize).is_multiple_of(BLOCK_SIZE));
        if extends_last {
            let block = self.blocks.last_mut().expect("last block exists");
            for coordinate in 0..self.dimension as usize {
                block.min[coordinate] = block.min[coordinate].min(vector[coordinate]);
                block.max[coordinate] = block.max[coordinate].max(vector[coordinate]);
            }
            block.count += 1;
        } else {
            self.blocks.push(BlockSummary {
                start: id,
                count: 1,
                min: vector.to_vec(),
                max: vector.to_vec(),
            });
        }
        Ok(())
    }

    pub fn transform_affine(&mut self, scale: f32, translation: &[f32]) -> Result<()> {
        if translation.len() != self.dimension as usize {
            return Err(SummaryError::InvalidLength(format!(
                "translation has {} coordinates, expected {}",
                translation.len(),
                self.dimension
            )));
        }
        for block in &mut self.blocks {
            block.transform_affine(scale, translation);
        }
        Ok(())
    }

    pub fn encoded_size(&self) -> usize {
        self.encode().map(|bytes| bytes.len()).unwrap_or(0)
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut output = Vec::with_capacity(
            32 + self.deleted.len() * 8 + self.blocks.len() * (8 + self.dimension as usize * 8),
        );
        output.extend_from_slice(MAGIC);
        output.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        output.extend_from_slice(&self.dimension.to_le_bytes());
        output.extend_from_slice(&self.block_size.to_le_bytes());
        output.extend_from_slice(&self.object_count.to_le_bytes());
        output.extend_from_slice(&self.live_count.to_le_bytes());
        output.extend_from_slice(&(self.deleted.len() as u32).to_le_bytes());
        for word in &self.deleted {
            output.extend_from_slice(&word.to_le_bytes());
        }
        output.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());
        for block in &self.blocks {
            output.extend_from_slice(&block.start.to_le_bytes());
            output.extend_from_slice(&block.count.to_le_bytes());
            for value in &block.min {
                output.extend_from_slice(&value.to_le_bytes());
            }
            for value in &block.max {
                output.extend_from_slice(&value.to_le_bytes());
            }
        }
        Ok(output)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut reader = BinaryReader::new(bytes);
        if reader.take(MAGIC.len())? != MAGIC {
            return Err(SummaryError::InvalidEncoding("bad magic".into()));
        }
        let version = reader.u32()?;
        if version != FORMAT_VERSION {
            return Err(SummaryError::InvalidEncoding(format!(
                "unsupported format version {version}"
            )));
        }
        let dimension = reader.u32()? as usize;
        let block_size = reader.u32()? as usize;
        let object_count = reader.u32()?;
        let live_count = reader.u64()?;
        let deleted_words = reader.u32()? as usize;
        if dimension == 0 || block_size == 0 || object_count == 0 {
            return Err(SummaryError::InvalidEncoding("empty summary".into()));
        }
        if block_size != BLOCK_SIZE {
            return Err(SummaryError::InvalidEncoding(format!(
                "unsupported block size {block_size}"
            )));
        }

        let mut deleted = Vec::with_capacity(deleted_words);
        for _ in 0..deleted_words {
            deleted.push(reader.u64()?);
        }

        let block_count = reader.u32()? as usize;
        let mut blocks = Vec::with_capacity(block_count);
        for _ in 0..block_count {
            let start = reader.u32()?;
            let count = reader.u32()? as usize;
            if count == 0 || count > block_size {
                return Err(SummaryError::InvalidEncoding("invalid block count".into()));
            }
            let minimum = reader.f32_vec(dimension)?;
            let maximum = reader.f32_vec(dimension)?;
            for coordinate in 0..dimension {
                if minimum[coordinate] > maximum[coordinate] {
                    return Err(SummaryError::InvalidEncoding(
                        "block minimum exceeds maximum".into(),
                    ));
                }
            }
            blocks.push(BlockSummary {
                start,
                count: count as u32,
                min: minimum,
                max: maximum,
            });
        }
        if reader.remaining() != 0 {
            return Err(SummaryError::InvalidEncoding("trailing bytes".into()));
        }

        let represented_objects: u64 = blocks.iter().map(|block| block.count as u64).sum();
        if represented_objects != object_count as u64 {
            return Err(SummaryError::InvalidEncoding(
                "block counts do not match object count".into(),
            ));
        }
        let deleted_count: u64 = deleted.iter().map(|word| word.count_ones() as u64).sum();
        if live_count != object_count as u64 - deleted_count {
            return Err(SummaryError::InvalidEncoding(
                "live count does not match tombstones".into(),
            ));
        }

        Ok(Self {
            dimension: dimension as u32,
            block_size: block_size as u32,
            object_count,
            live_count,
            deleted,
            blocks,
        })
    }
}

struct BinaryReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> BinaryReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self.position + length;
        if end > self.bytes.len() {
            return Err(SummaryError::InvalidEncoding(
                "unexpected end of buffer".into(),
            ));
        }
        let slice = &self.bytes[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f32_vec(&mut self, dimension: usize) -> Result<Vec<f32>> {
        let mut values = Vec::with_capacity(dimension);
        for _ in 0..dimension {
            values.push(self.f32()?);
        }
        Ok(values)
    }
}

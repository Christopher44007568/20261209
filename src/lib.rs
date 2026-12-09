//! Compact nearest-neighbor distance summaries with exact top-k ranking.
//!
//! The summary stores bounding boxes for fixed-size vector blocks and a
//! persistent deletion bitmap. Queries use the boxes as valid lower bounds and
//! rerank every vector that can affect the deterministic top-k result.

pub mod error;
pub mod index;
pub mod metrics;
pub mod summary;
pub mod topk;
pub mod vector;

pub use error::{Result, SummaryError};
pub use index::{count_rank_inversions, NeighborIndex};
pub use metrics::LatencyStats;
pub use summary::{BlockSummary, DistanceSummary, BLOCK_SIZE, FORMAT_VERSION, MAGIC};
pub use topk::Hit;
pub use vector::{distance_squared, generate_uniform_vectors, DeterministicRng, VectorTable};

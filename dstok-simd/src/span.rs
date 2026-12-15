//! Span type shared by all kernels (identical to dstok-core's, redefined here
//! so dstok-simd has no upward dependency on the oracle crate — the oracle
//! depends on the model, not on us, and we must not import it).

use smallvec::SmallVec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

pub type SpanList = SmallVec<[Span; 64]>;

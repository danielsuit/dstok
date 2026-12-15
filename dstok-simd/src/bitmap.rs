//! Bitmap utilities shared across kernels.
//!
//! The vectorized scanners classify 16/32/64 bytes at once into a class bit
//! per byte (letter / digit / space / newline / other). The bitmaps are then
//! reduced into spans by a scalar epilogue that consumes the popcount-ranked
//! boundaries. Keeping the bitmap ops here lets every tier share the span
//! reconstruction logic (and thus its bugs — covered by the differential
//! tests against the scalar oracle).

/// Pack a per-byte boolean into a u64 bitmask (lane i → bit i).
#[inline(always)]
pub fn mask_to_u64(mask: [u8; 8]) -> u64 {
    u64::from_ne_bytes(mask)
}

/// Iterate the set bits of `bits` in ascending lane order. Yields lane index
/// (0..64). Used by the span epilogue to find class transitions.
#[inline(always)]
pub fn each_set_bit(bits: u64, mut f: impl FnMut(usize)) {
    let mut b = bits;
    while b != 0 {
        let lane = b.trailing_zeros() as usize;
        f(lane);
        b &= b - 1;
    }
}

/// Count leading bytes that share the class of byte 0, given a per-byte class
/// bitmask `is_same_class` (1 where the byte matches the reference class).
/// Returns the run length (1..=N).
#[inline(always)]
pub fn run_length(is_same: u64) -> u32 {
    // leading ones count. If bit 0 is 0, run length is 0.
    if is_same & 1 == 0 {
        return 0;
    }
    let inv = !is_same;
    if inv == 0 {
        return 64;
    }
    inv.trailing_zeros()
}

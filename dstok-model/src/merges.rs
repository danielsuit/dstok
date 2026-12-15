//! The merge table: adjacent (id_a, id_b) → (rank, result_id).
//! Lower rank = merged first. `result_id` is the token id the pair merges into.
//!
//! Stored as a hashmap from the packed pair key `(a as u64) | ((b as u64) <<
//! 32)` to `(rank, result_id)`. Lookups are the inner loop of the BPE merge;
//! we keep the map flat and the key a single u64 so hashing is one word.
//! O4-note: id-pair lookup means the merge loop never reconstructs symbol
//! bytes — it works entirely in id space, which is far cheaper.

use std::collections::HashMap;

/// The merge rules for a BPE artifact.
#[derive(Debug, Clone, Default)]
pub struct Merges {
    /// packed (a,b) -> (rank, result_id)
    map: HashMap<u64, (u32, crate::TokenId)>,
    flash: Option<Box<FlashPairs>>,
}

// The pinned Flash vocabulary assigns a result ID of 259 + rank to each
// merge. Two 17-bit input IDs and the result therefore fit in one word.
// The generic rank/result maps remain independent for full encoding.
#[derive(Debug, Clone)]
struct FlashPairs {
    bytes: Box<[u32]>,
    other: Box<[u64]>,
}

impl FlashPairs {
    const BITS: usize = 17;
    const LIMIT: u32 = 1 << Self::BITS;
    const TABLE_BITS: usize = 18;
    const FIRST_MERGE: u32 = 259;

    #[inline]
    fn key(left: u32, right: u32) -> u64 {
        (u64::from(left) << Self::BITS) | u64::from(right)
    }

    #[inline]
    fn bucket(key: u64) -> usize {
        (key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - Self::TABLE_BITS)) as usize
    }

    #[inline(always)]
    fn result(&self, left: u32, right: u32) -> u32 {
        let (a, b) = (left.wrapping_sub(3), right.wrapping_sub(3));
        if a < 256 && b < 256 {
            return self.bytes[(a * 256 + b) as usize];
        }
        if (left | right) >= Self::LIMIT {
            return 0;
        }
        let key = Self::key(left, right);
        let mut i = Self::bucket(key);
        loop {
            let entry = self.other[i];
            if entry == 0 {
                return 0;
            }
            if entry >> Self::BITS == key {
                return entry as u32 & (Self::LIMIT - 1);
            }
            i = (i + 1) & (self.other.len() - 1);
        }
    }
}

impl Merges {
    /// Build from `(a, b, result_id)` triples in rank order (rank = index).
    pub fn from_triples<
        I: IntoIterator<Item = (crate::TokenId, crate::TokenId, crate::TokenId)>,
    >(
        iter: I,
    ) -> Self {
        let mut m = Merges::default();
        for (rank, (a, b, c)) in iter.into_iter().enumerate() {
            m.map.insert(pack(a, b), (rank as u32, c));
        }
        m
    }

    /// Build from `(a, b)` pairs in rank order; result_id is inferred from the
    /// vocab at load time by the loader (this convenience leaves it as `a`'s
    /// fallback and should be patched via `set_result`).
    pub fn from_pairs<I: IntoIterator<Item = (crate::TokenId, crate::TokenId)>>(iter: I) -> Self {
        let mut m = Merges::default();
        for (rank, (a, b)) in iter.into_iter().enumerate() {
            m.map.insert(pack(a, b), (rank as u32, a)); // placeholder; loader sets real result
        }
        m
    }

    /// Set the result_id for an existing (a,b) rule (used by the loader once
    /// it has resolved the merged symbol's id).
    pub fn set_result(&mut self, a: crate::TokenId, b: crate::TokenId, result: crate::TokenId) {
        if let Some(slot) = self.map.get_mut(&pack(a, b)) {
            slot.1 = result;
            self.flash = None;
        }
    }

    // Build only after the loader verifies the fixed Flash digest and shape.
    // The count-only merge also requires that newly formed pairs always
    // have higher ranks than the rule that created one of their inputs.
    pub(crate) fn prepare_flash_pairs(&mut self) -> bool {
        let mut pairs = FlashPairs {
            bytes: vec![0; 256 * 256].into_boxed_slice(),
            other: vec![0; 1 << FlashPairs::TABLE_BITS].into_boxed_slice(),
        };
        for (&key, &(rank, result)) in &self.map {
            let (left, right) = (key as u32, (key >> 32) as u32);
            if (left | right | result) >= FlashPairs::LIMIT
                || result != rank + FlashPairs::FIRST_MERGE
                || left.max(right) >= result
            {
                return false;
            }
            let (a, b) = (left.wrapping_sub(3), right.wrapping_sub(3));
            if a < 256 && b < 256 {
                pairs.bytes[(a * 256 + b) as usize] = result;
            } else {
                let key = FlashPairs::key(left, right);
                let mut i = FlashPairs::bucket(key);
                while pairs.other[i] != 0 {
                    i = (i + 1) & (pairs.other.len() - 1);
                }
                pairs.other[i] = (key << FlashPairs::BITS) | u64::from(result);
            }
        }
        self.flash = Some(Box::new(pairs));
        true
    }

    /// The rank of merging the adjacent pair (a, b), or None if no merge rule.
    #[inline]
    pub fn rank(&self, a: crate::TokenId, b: crate::TokenId) -> Option<u32> {
        self.map.get(&pack(a, b)).map(|(r, _)| *r)
    }

    /// The result token id of merging (a, b), or None if no merge rule.
    #[inline]
    pub fn result_of(&self, a: crate::TokenId, b: crate::TokenId) -> Option<crate::TokenId> {
        self.map.get(&pack(a, b)).map(|(_, c)| *c)
    }

    /// The (rank, result_id) of merging (a, b), or None if no merge rule.
    #[inline(always)]
    pub fn rule(&self, a: crate::TokenId, b: crate::TokenId) -> Option<(u32, crate::TokenId)> {
        if let Some(pairs) = &self.flash {
            let result = pairs.result(a, b);
            return (result != 0).then(|| (result - FlashPairs::FIRST_MERGE, result));
        }
        self.map.get(&pack(a, b)).copied()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[inline]
fn pack(a: crate::TokenId, b: crate::TokenId) -> u64 {
    (a as u64) | ((b as u64) << 32)
}

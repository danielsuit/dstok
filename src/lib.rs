//! Public API for exact, hash-pinned model token counting.
//!
//! `dstok` supports exact pinned tokenizer artifacts for GLM-5.2,
//! DeepSeek-V4-Flash, DeepSeek-V4.1-Flash, and Qwen3.8-27B. The loader fails
//! closed for any other artifact.
//!
//! # Example
//!
//! ```no_run
//! use dstok::Tokenizer;
//!
//! let tokenizer = Tokenizer::from_file("tokenizer.json")?;
//! let tokens = tokenizer.count("<|user|>Count this exactly.");
//! assert!(tokens > 0);
//! # Ok::<(), dstok::LoadError>(())
//! ```
//!
//! Input must already be rendered with the model's chat template. This crate
//! deliberately does not render chat requests.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

pub use dstok_fast::{CacheStats, Encoding};
pub use dstok_model::loader::LoadError;
pub use dstok_model::{Artifact, TokenId, TokenizerProfile};

/// An exact tokenizer for one pinned supported artifact.
///
/// Clones share the immutable artifact and are safe to use across threads.
/// Count caches are process-wide, bounded, and keyed by the artifact digest
/// plus complete input bytes.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    artifact: Arc<Artifact>,
}

impl Tokenizer {
    /// Load and verify a supported `tokenizer.json` file.
    ///
    /// Files with any digest or structural difference from the supported
    /// artifact are rejected.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        let artifact = dstok_model::loader::load_supported_path(path)?;
        Ok(Self {
            artifact: Arc::new(artifact),
        })
    }

    /// Load and verify supported tokenizer JSON bytes.
    ///
    /// This is useful when an application embeds or downloads the artifact
    /// through its own asset pipeline.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LoadError> {
        let artifact = dstok_model::loader::load_supported_bytes(bytes)?;
        Ok(Self {
            artifact: Arc::new(artifact),
        })
    }

    /// Return the verified low-level artifact.
    pub fn artifact(&self) -> &Artifact {
        &self.artifact
    }

    /// Return the exact supported profile selected by artifact digest.
    pub fn profile(&self) -> TokenizerProfile {
        self.artifact.config.profile
    }

    /// Count tokens without materializing token IDs or offsets.
    ///
    /// Tokenizer-level truncation is applied once after the exact count.
    pub fn count(&self, rendered_prompt: &str) -> usize {
        dstok_fast::count(&self.artifact, rendered_prompt)
    }

    /// Count a large rendered prompt using up to `threads` workers.
    /// DeepSeek V4.1 Flash shares work at added-token and verified pretoken
    /// boundaries. Small Flash inputs run serially, as do requests with
    /// zero or one worker.
    pub fn count_parallel(&self, rendered_prompt: &str, threads: usize) -> usize {
        dstok_fast::count_parallel(&self.artifact, rendered_prompt, threads)
    }

    /// Count a one-off input without looking up or retaining any prompt
    /// bytes in shared caches. V4.1 Flash uses up to `threads` workers.
    /// Other profiles use the serial core tokenizer.
    pub fn count_once(&self, rendered_prompt: &str, threads: usize) -> usize {
        dstok_fast::count_once(&self.artifact, rendered_prompt, threads)
    }

    /// Count tokens and return per-call cache statistics.
    pub fn count_with_stats(&self, rendered_prompt: &str) -> (usize, CacheStats) {
        dstok_fast::count_with_stats(&self.artifact, rendered_prompt)
    }

    /// Encode the complete token IDs, byte offsets, and special-token mask.
    ///
    /// Count-only segment-cache entries are not used for this API because they
    /// intentionally retain counts rather than complete token runs.
    pub fn encode(&self, rendered_prompt: &str) -> Encoding {
        dstok_fast::encode(&self.artifact, rendered_prompt)
    }

    /// Encode only token IDs.
    pub fn encode_ids(&self, rendered_prompt: &str) -> Vec<TokenId> {
        dstok_fast::encode_ids_only(&self.artifact, rendered_prompt)
    }

    /// Invalidate all process-wide dstok count caches.
    ///
    /// This affects every [`Tokenizer`] instance in the process.
    pub fn clear_caches(&self) {
        dstok_fast::clear_global_cache();
    }
}

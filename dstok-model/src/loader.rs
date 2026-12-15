//! Strict, hash-verified artifact loading.
//!
//! The HF JSON path accepts only exact pinned production profiles. Unknown or
//! partially-understood shapes fail closed instead of being assigned a guessed
//! tokenizer family.

use crate::config::{
    AddedToken, BpeConfig, ByteLevelConfig, DecoderKind, NormalizerKind, PostProcessorKind,
    PreTokenizerKind, SplitBehavior, SplitConfig, SplitPattern, TokenizerConfig, TokenizerProfile,
    DEEPSEEK_V41_FLASH_TOKENIZER_SHA256, DEEPSEEK_V4_FLASH_CJK_REGEX,
    DEEPSEEK_V4_FLASH_DIGIT_REGEX, DEEPSEEK_V4_FLASH_TEXT_REGEX,
    DEEPSEEK_V4_FLASH_TOKENIZER_SHA256, GLM52_SPLIT_REGEX, GLM52_TOKENIZER_SHA256,
    QWEN38_27B_SPLIT_REGEX, QWEN38_27B_TOKENIZER_SHA256,
};
use crate::family::ModelId;
use crate::vocab::{Symbol, Vocab};
use crate::{Artifact, ArtifactFormat, Merges, Provenance, TokenId};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// Failure to load or validate a tokenizer artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// The artifact could not be read.
    Io(String),
    /// The artifact format was recognized but malformed.
    Parse(String),
    /// The caller-supplied BLAKE3 digest did not match.
    HashMismatch,
    /// The artifact is valid data but outside dstok's supported contract.
    Unsupported(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(message) => write!(f, "I/O error: {message}"),
            Self::Parse(message) => write!(f, "invalid tokenizer artifact: {message}"),
            Self::HashMismatch => f.write_str("artifact BLAKE3 mismatch"),
            Self::Unsupported(message) => write!(f, "unsupported tokenizer artifact: {message}"),
        }
    }
}

impl std::error::Error for LoadError {}

pub fn load_path(path: impl AsRef<Path>, expected_hash: [u8; 32]) -> Result<Artifact, LoadError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|error| LoadError::Io(error.to_string()))?;
    load_bytes(
        &bytes,
        expected_hash,
        Some(path.to_string_lossy().into_owned()),
    )
}

/// Load any exact tokenizer artifact supported by this dstok release.
pub fn load_supported_path(path: impl AsRef<Path>) -> Result<Artifact, LoadError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|error| LoadError::Io(error.to_string()))?;
    load_artifact(&bytes, None, Some(path.to_string_lossy().into_owned()))
}

/// Load any exact supported tokenizer from memory.
pub fn load_supported_bytes(bytes: &[u8]) -> Result<Artifact, LoadError> {
    load_artifact(bytes, None, None)
}

/// Load the pinned GLM-5.2 tokenizer while enforcing its embedded SHA-256.
pub fn load_glm52_path(path: impl AsRef<Path>) -> Result<Artifact, LoadError> {
    load_profile_path(path, TokenizerProfile::Glm52)
}

/// Load the pinned GLM-5.2 tokenizer from memory.
///
/// The artifact's embedded SHA-256 must match the supported tokenizer exactly;
/// callers do not need to calculate or supply a digest.
pub fn load_glm52_bytes(bytes: &[u8]) -> Result<Artifact, LoadError> {
    load_profile_bytes(bytes, TokenizerProfile::Glm52)
}

/// Load the pinned DeepSeek-V4-Flash tokenizer artifact.
pub fn load_deepseek_v4_flash_path(path: impl AsRef<Path>) -> Result<Artifact, LoadError> {
    load_profile_path(path, TokenizerProfile::DeepSeekV4Flash)
}

/// Load pinned DeepSeek-V4-Flash tokenizer JSON bytes.
pub fn load_deepseek_v4_flash_bytes(bytes: &[u8]) -> Result<Artifact, LoadError> {
    load_profile_bytes(bytes, TokenizerProfile::DeepSeekV4Flash)
}

/// Load the pinned DeepSeek-V4.1-Flash tokenizer artifact.
pub fn load_deepseek_v41_flash_path(path: impl AsRef<Path>) -> Result<Artifact, LoadError> {
    load_profile_path(path, TokenizerProfile::DeepSeekV41Flash)
}

/// Load pinned DeepSeek-V4.1-Flash tokenizer JSON bytes.
pub fn load_deepseek_v41_flash_bytes(bytes: &[u8]) -> Result<Artifact, LoadError> {
    load_profile_bytes(bytes, TokenizerProfile::DeepSeekV41Flash)
}

/// Load the pinned Qwen3.8-27B tokenizer artifact.
pub fn load_qwen38_27b_path(path: impl AsRef<Path>) -> Result<Artifact, LoadError> {
    load_profile_path(path, TokenizerProfile::Qwen38_27B)
}

/// Load pinned Qwen3.8-27B tokenizer JSON bytes.
pub fn load_qwen38_27b_bytes(bytes: &[u8]) -> Result<Artifact, LoadError> {
    load_profile_bytes(bytes, TokenizerProfile::Qwen38_27B)
}

fn load_profile_path(
    path: impl AsRef<Path>,
    expected_profile: TokenizerProfile,
) -> Result<Artifact, LoadError> {
    require_profile(load_supported_path(path)?, expected_profile)
}

fn load_profile_bytes(
    bytes: &[u8],
    expected_profile: TokenizerProfile,
) -> Result<Artifact, LoadError> {
    require_profile(load_supported_bytes(bytes)?, expected_profile)
}

fn require_profile(
    artifact: Artifact,
    expected_profile: TokenizerProfile,
) -> Result<Artifact, LoadError> {
    if artifact.config.profile == expected_profile {
        Ok(artifact)
    } else {
        Err(LoadError::Unsupported(format!(
            "tokenizer is {:?}, expected {:?}",
            artifact.config.profile, expected_profile
        )))
    }
}

pub fn load_bytes(
    bytes: &[u8],
    expected_hash: [u8; 32],
    source: Option<String>,
) -> Result<Artifact, LoadError> {
    load_artifact(bytes, Some(expected_hash), source)
}

fn load_artifact(
    bytes: &[u8],
    expected_hash: Option<[u8; 32]>,
    source: Option<String>,
) -> Result<Artifact, LoadError> {
    let actual = blake3(bytes);
    if expected_hash.is_some_and(|expected| expected != actual) {
        return Err(LoadError::HashMismatch);
    }
    // HF parsing still verifies the exact profile SHA-256 on every load.
    let mut artifact = parse(bytes)?;
    artifact.vocab.finalize_byte_table();
    artifact.vocab.finalize_decode_table();
    if artifact.config.profile == TokenizerProfile::DeepSeekV41Flash {
        artifact.vocab.prepare_flash_words();
        if !artifact.merges.prepare_flash_pairs() {
            return Err(LoadError::Unsupported("unexpected V4.1 merge order".into()));
        }
    }
    artifact.provenance.blake3 = actual;
    artifact.provenance.source_path = source;
    Ok(artifact)
}

fn parse(bytes: &[u8]) -> Result<Artifact, LoadError> {
    if bytes.first().copied() == Some(b'{') {
        return parse_hf_json(bytes);
    }
    if bytes.iter().take(64).any(|&byte| byte == b' ') && bytes.iter().all(|&byte| byte != b'{') {
        return parse_tiktoken(bytes);
    }
    Err(LoadError::Unsupported("unknown artifact format".into()))
}

#[derive(Debug)]
struct VocabEntry {
    symbol: Symbol,
    added: bool,
    special: bool,
}

fn parse_hf_json(bytes: &[u8]) -> Result<Artifact, LoadError> {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let profile = match digest {
        GLM52_TOKENIZER_SHA256 => TokenizerProfile::Glm52,
        DEEPSEEK_V4_FLASH_TOKENIZER_SHA256 => TokenizerProfile::DeepSeekV4Flash,
        DEEPSEEK_V41_FLASH_TOKENIZER_SHA256 => TokenizerProfile::DeepSeekV41Flash,
        QWEN38_27B_TOKENIZER_SHA256 => TokenizerProfile::Qwen38_27B,
        _ => {
            return Err(LoadError::Unsupported(format!(
                "HF JSON is not a pinned supported artifact (sha256={})",
                hex(&digest)
            )))
        }
    };

    let root: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|error| LoadError::Parse(error.to_string()))?;
    let object = root
        .as_object()
        .ok_or_else(|| LoadError::Parse("root must be an object".into()))?;

    let normalizer = parse_and_validate_normalizer(profile, object.get("normalizer"))?;
    if object
        .get("truncation")
        .is_some_and(|value| !value.is_null())
    {
        return Err(LoadError::Unsupported(
            "pinned tokenizer truncation must be null".into(),
        ));
    }
    if object.get("padding").is_some_and(|value| !value.is_null()) {
        return Err(LoadError::Unsupported(
            "pinned tokenizer padding must be null".into(),
        ));
    }

    let pre_tokenizer = parse_pre_tokenizer(required(object, "pre_tokenizer")?)?;
    validate_pre_tokenizer(profile, &pre_tokenizer)?;
    let post_processor = parse_post_processor(required(object, "post_processor")?)?;
    let decoder = parse_decoder(required(object, "decoder")?)?;
    validate_byte_level_tail(profile, &post_processor, &decoder)?;

    let model = required_object(object, "model")?;
    require_string(model, "type", "BPE")?;
    let bpe = BpeConfig {
        dropout: optional_f32(model, "dropout")?,
        unk_token: optional_string(model, "unk_token")?,
        continuing_subword_prefix: optional_string(model, "continuing_subword_prefix")?,
        end_of_word_suffix: optional_string(model, "end_of_word_suffix")?,
        fuse_unk: required_bool(model, "fuse_unk")?,
        byte_fallback: required_bool(model, "byte_fallback")?,
        ignore_merges: optional_bool(model, "ignore_merges")?.unwrap_or(false),
    };
    validate_bpe(profile, &bpe)?;

    let added_tokens = parse_added_tokens(required(object, "added_tokens")?)?;
    let mut entries = parse_vocab(required(model, "vocab")?)?;
    for token in &added_tokens {
        merge_added_entry(
            &mut entries,
            token.id,
            VocabEntry {
                symbol: Symbol::from_slice(token.content.as_bytes()),
                added: true,
                special: token.special,
            },
        )?;
    }
    let mut vocab = Vocab::default();
    for (expected, (id, entry)) in entries.into_iter().enumerate() {
        if id as usize != expected {
            return Err(LoadError::Parse(format!(
                "vocabulary id gap: expected {expected}, found {id}"
            )));
        }
        vocab
            .insert_at(id, entry.symbol, entry.added, entry.special)
            .map_err(LoadError::Parse)?;
    }

    let merges = parse_merges(required(model, "merges")?, &vocab)?;
    let expected_shape = match profile {
        TokenizerProfile::Glm52 => (154_856, 321_649, 36),
        TokenizerProfile::DeepSeekV4Flash | TokenizerProfile::DeepSeekV41Flash => {
            (129_280, 127_741, 1_283)
        }
        TokenizerProfile::Qwen38_27B => (248_077, 247_587, 33),
        TokenizerProfile::Synthetic => unreachable!("synthetic profiles are not loaded from HF"),
    };
    if (vocab.len(), merges.len(), added_tokens.len()) != expected_shape {
        return Err(LoadError::Unsupported(format!(
            "unexpected {:?} artifact shape: vocab={}, merges={}, added={}",
            profile,
            vocab.len(),
            merges.len(),
            added_tokens.len()
        )));
    }

    let special_tokens = added_tokens
        .iter()
        .filter(|token| token.special)
        .map(|token| token.content.clone())
        .collect();
    let config = TokenizerConfig {
        profile,
        family: match profile {
            TokenizerProfile::Glm52 => ModelId::Glm5,
            TokenizerProfile::DeepSeekV4Flash => ModelId::DeepSeekV4Flash,
            TokenizerProfile::DeepSeekV41Flash => ModelId::DeepSeekV41Flash,
            TokenizerProfile::Qwen38_27B => ModelId::Qwen38_27B,
            TokenizerProfile::Synthetic => unreachable!(),
        },
        special_tokens,
        split_specials: !added_tokens.is_empty(),
        ignore_merges: bpe.ignore_merges,
        bpe,
        added_tokens,
        pre_tokenizer: Some(pre_tokenizer),
        post_processor: Some(post_processor),
        decoder: Some(decoder),
        normalizer,
        normalizer_is_none: normalizer == NormalizerKind::None,
        truncation: crate::Truncation::None,
        padding: None,
    };

    Ok(Artifact {
        vocab,
        merges,
        config,
        provenance: Provenance {
            format_version: required_string(object, "version")?.to_owned(),
            ..empty_provenance(ArtifactFormat::HfTokenizersJson)
        },
    })
}

fn parse_vocab(value: &serde_json::Value) -> Result<BTreeMap<TokenId, VocabEntry>, LoadError> {
    let object = value
        .as_object()
        .ok_or_else(|| LoadError::Unsupported("GLM vocab must be an object".into()))?;
    let mut entries = BTreeMap::new();
    for (token, id_value) in object {
        let id = as_token_id(id_value, "model.vocab id")?;
        insert_entry(
            &mut entries,
            id,
            VocabEntry {
                symbol: Symbol::from_slice(token.as_bytes()),
                added: false,
                special: false,
            },
        )?;
    }
    Ok(entries)
}

fn insert_entry(
    entries: &mut BTreeMap<TokenId, VocabEntry>,
    id: TokenId,
    entry: VocabEntry,
) -> Result<(), LoadError> {
    if entries.insert(id, entry).is_some() {
        return Err(LoadError::Parse(format!("duplicate token id {id}")));
    }
    Ok(())
}

fn merge_added_entry(
    entries: &mut BTreeMap<TokenId, VocabEntry>,
    id: TokenId,
    added: VocabEntry,
) -> Result<(), LoadError> {
    if let Some(existing) = entries.get_mut(&id) {
        if existing.symbol != added.symbol {
            return Err(LoadError::Parse(format!(
                "added token id {id} conflicts with the base vocabulary"
            )));
        }
        existing.added = true;
        existing.special = added.special;
        return Ok(());
    }
    entries.insert(id, added);
    Ok(())
}

fn parse_merges(value: &serde_json::Value, vocab: &Vocab) -> Result<Merges, LoadError> {
    let array = value
        .as_array()
        .ok_or_else(|| LoadError::Parse("model.merges must be an array".into()))?;
    let mut triples = Vec::with_capacity(array.len());
    for (rank, value) in array.iter().enumerate() {
        let (left, right) = match value {
            serde_json::Value::String(pair) => pair
                .split_once(' ')
                .ok_or_else(|| LoadError::Parse(format!("invalid merge string at rank {rank}")))?,
            serde_json::Value::Array(pair) if pair.len() == 2 => {
                let left = pair[0].as_str().ok_or_else(|| {
                    LoadError::Parse(format!("invalid left merge token at rank {rank}"))
                })?;
                let right = pair[1].as_str().ok_or_else(|| {
                    LoadError::Parse(format!("invalid right merge token at rank {rank}"))
                })?;
                (left, right)
            }
            _ => {
                return Err(LoadError::Parse(format!(
                    "invalid merge entry at rank {rank}"
                )));
            }
        };
        let left_symbol = Symbol::from_slice(left.as_bytes());
        let right_symbol = Symbol::from_slice(right.as_bytes());
        let mut merged = left_symbol.clone();
        merged.extend_from_slice(&right_symbol);
        let left_id = vocab
            .id_of(&left_symbol)
            .ok_or_else(|| LoadError::Parse(format!("unknown left merge token at rank {rank}")))?;
        let right_id = vocab
            .id_of(&right_symbol)
            .ok_or_else(|| LoadError::Parse(format!("unknown right merge token at rank {rank}")))?;
        let result_id = vocab
            .id_of(&merged)
            .ok_or_else(|| LoadError::Parse(format!("unknown merge result at rank {rank}")))?;
        triples.push((left_id, right_id, result_id));
    }
    Ok(Merges::from_triples(triples))
}

fn parse_added_tokens(value: &serde_json::Value) -> Result<Vec<AddedToken>, LoadError> {
    let array = value
        .as_array()
        .ok_or_else(|| LoadError::Parse("added_tokens must be an array".into()))?;
    array
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let object = value.as_object().ok_or_else(|| {
                LoadError::Parse(format!("added_tokens[{index}] must be an object"))
            })?;
            Ok(AddedToken {
                id: as_token_id(required(object, "id")?, "added token id")?,
                content: required_string(object, "content")?.to_string(),
                single_word: required_bool(object, "single_word")?,
                lstrip: required_bool(object, "lstrip")?,
                rstrip: required_bool(object, "rstrip")?,
                normalized: required_bool(object, "normalized")?,
                special: required_bool(object, "special")?,
            })
        })
        .collect()
}

fn parse_pre_tokenizer(value: &serde_json::Value) -> Result<PreTokenizerKind, LoadError> {
    let object = value
        .as_object()
        .ok_or_else(|| LoadError::Parse("pre_tokenizer must be an object".into()))?;
    match required_string(object, "type")? {
        "Sequence" => {
            let children = required(object, "pretokenizers")?
                .as_array()
                .ok_or_else(|| LoadError::Parse("pretokenizers must be an array".into()))?;
            children
                .iter()
                .map(parse_pre_tokenizer)
                .collect::<Result<Vec<_>, _>>()
                .map(PreTokenizerKind::Sequence)
        }
        "Split" => {
            let pattern_object = required_object(object, "pattern")?;
            let pattern = if let Some(regex) = pattern_object.get("Regex") {
                SplitPattern::Regex(
                    regex
                        .as_str()
                        .ok_or_else(|| LoadError::Parse("Split Regex must be a string".into()))?
                        .to_string(),
                )
            } else if let Some(string) = pattern_object.get("String") {
                SplitPattern::String(
                    string
                        .as_str()
                        .ok_or_else(|| LoadError::Parse("Split String must be a string".into()))?
                        .to_string(),
                )
            } else {
                return Err(LoadError::Unsupported(
                    "unknown Split pattern representation".into(),
                ));
            };
            Ok(PreTokenizerKind::Split(SplitConfig {
                pattern,
                behavior: parse_split_behavior(required_string(object, "behavior")?)?,
                invert: required_bool(object, "invert")?,
            }))
        }
        "ByteLevel" => Ok(PreTokenizerKind::ByteLevel(parse_byte_level(object)?)),
        other => Err(LoadError::Unsupported(format!(
            "pre-tokenizer type {other}"
        ))),
    }
}

fn validate_pre_tokenizer(
    profile: TokenizerProfile,
    pre_tokenizer: &PreTokenizerKind,
) -> Result<(), LoadError> {
    match profile {
        TokenizerProfile::Glm52 => validate_two_stage_pre_tokenizer(
            pre_tokenizer,
            GLM52_SPLIT_REGEX,
            ByteLevelConfig {
                add_prefix_space: false,
                trim_offsets: true,
                use_regex: false,
            },
        ),
        TokenizerProfile::Qwen38_27B => validate_two_stage_pre_tokenizer(
            pre_tokenizer,
            QWEN38_27B_SPLIT_REGEX,
            ByteLevelConfig {
                add_prefix_space: false,
                trim_offsets: false,
                use_regex: false,
            },
        ),
        TokenizerProfile::DeepSeekV4Flash | TokenizerProfile::DeepSeekV41Flash => {
            validate_deepseek_pre_tokenizer(pre_tokenizer)
        }
        TokenizerProfile::Synthetic => unreachable!(),
    }
}

fn validate_two_stage_pre_tokenizer(
    pre_tokenizer: &PreTokenizerKind,
    expected_regex: &str,
    expected_byte_level: ByteLevelConfig,
) -> Result<(), LoadError> {
    let PreTokenizerKind::Sequence(children) = pre_tokenizer else {
        return Err(LoadError::Unsupported(
            "pre-tokenizer must be a Sequence".into(),
        ));
    };
    if children.len() != 2 {
        return Err(LoadError::Unsupported(
            "pre-tokenizer Sequence must have two children".into(),
        ));
    }
    match (&children[0], &children[1]) {
        (
            PreTokenizerKind::Split(SplitConfig {
                pattern: SplitPattern::Regex(pattern),
                behavior: SplitBehavior::Isolated,
                invert: false,
            }),
            PreTokenizerKind::ByteLevel(byte_level),
        ) if pattern == expected_regex && *byte_level == expected_byte_level => Ok(()),
        _ => Err(LoadError::Unsupported(
            "Split/ByteLevel configuration differs from the pinned profile".into(),
        )),
    }
}

fn validate_deepseek_pre_tokenizer(pre_tokenizer: &PreTokenizerKind) -> Result<(), LoadError> {
    let expected_splits = [
        DEEPSEEK_V4_FLASH_DIGIT_REGEX,
        DEEPSEEK_V4_FLASH_CJK_REGEX,
        DEEPSEEK_V4_FLASH_TEXT_REGEX,
    ];
    let PreTokenizerKind::Sequence(children) = pre_tokenizer else {
        return Err(LoadError::Unsupported(
            "DeepSeek Flash pre-tokenizer must be a Sequence".into(),
        ));
    };
    if children.len() != 4 {
        return Err(LoadError::Unsupported(
            "DeepSeek Flash pre-tokenizer Sequence must have four children".into(),
        ));
    }
    for (child, expected) in children[..3].iter().zip(expected_splits) {
        if !matches!(
            child,
            PreTokenizerKind::Split(SplitConfig {
                pattern: SplitPattern::Regex(pattern),
                behavior: SplitBehavior::Isolated,
                invert: false,
            }) if pattern == expected
        ) {
            return Err(LoadError::Unsupported(
                "DeepSeek Flash Split configuration differs from the pinned profile".into(),
            ));
        }
    }
    match &children[3] {
        PreTokenizerKind::ByteLevel(ByteLevelConfig {
            add_prefix_space: false,
            trim_offsets: true,
            use_regex: false,
        }) => Ok(()),
        _ => Err(LoadError::Unsupported(
            "DeepSeek Flash ByteLevel configuration differs from the pinned profile".into(),
        )),
    }
}

fn parse_and_validate_normalizer(
    profile: TokenizerProfile,
    value: Option<&serde_json::Value>,
) -> Result<NormalizerKind, LoadError> {
    match profile {
        TokenizerProfile::Glm52 if value.is_some_and(serde_json::Value::is_null) => {
            Ok(NormalizerKind::None)
        }
        TokenizerProfile::DeepSeekV4Flash | TokenizerProfile::DeepSeekV41Flash => {
            let object = value
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| {
                    LoadError::Unsupported("DeepSeek normalizer must be a Sequence".into())
                })?;
            require_string(object, "type", "Sequence")?;
            let children = required(object, "normalizers")?
                .as_array()
                .ok_or_else(|| LoadError::Parse("normalizers must be an array".into()))?;
            if children.is_empty() {
                Ok(NormalizerKind::None)
            } else {
                Err(LoadError::Unsupported(
                    "DeepSeek normalizer Sequence must be empty".into(),
                ))
            }
        }
        TokenizerProfile::Qwen38_27B => {
            let object = value
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| LoadError::Unsupported("Qwen normalizer must be NFC".into()))?;
            require_string(object, "type", "NFC")?;
            Ok(NormalizerKind::Nfc)
        }
        TokenizerProfile::Synthetic => unreachable!(),
        _ => Err(LoadError::Unsupported(
            "normalizer differs from the pinned profile".into(),
        )),
    }
}

fn validate_bpe(profile: TokenizerProfile, bpe: &BpeConfig) -> Result<(), LoadError> {
    let expected_affixes = match profile {
        TokenizerProfile::Qwen38_27B => (Some(""), Some("")),
        TokenizerProfile::Glm52
        | TokenizerProfile::DeepSeekV4Flash
        | TokenizerProfile::DeepSeekV41Flash => (None, None),
        TokenizerProfile::Synthetic => unreachable!(),
    };
    let expected_ignore_merges = profile == TokenizerProfile::Glm52;
    if bpe.dropout.is_some()
        || bpe.unk_token.is_some()
        || bpe.continuing_subword_prefix.as_deref() != expected_affixes.0
        || bpe.end_of_word_suffix.as_deref() != expected_affixes.1
        || bpe.fuse_unk
        || bpe.byte_fallback
        || bpe.ignore_merges != expected_ignore_merges
    {
        return Err(LoadError::Unsupported(format!(
            "unexpected BPE flags for {profile:?}"
        )));
    }
    Ok(())
}

fn validate_byte_level_tail(
    profile: TokenizerProfile,
    post_processor: &PostProcessorKind,
    decoder: &DecoderKind,
) -> Result<(), LoadError> {
    let (post_expected, decoder_expected) = match profile {
        TokenizerProfile::Glm52
        | TokenizerProfile::DeepSeekV4Flash
        | TokenizerProfile::DeepSeekV41Flash => (
            ByteLevelConfig {
                add_prefix_space: true,
                trim_offsets: false,
                use_regex: true,
            },
            ByteLevelConfig {
                add_prefix_space: true,
                trim_offsets: true,
                use_regex: true,
            },
        ),
        TokenizerProfile::Qwen38_27B => (
            ByteLevelConfig {
                add_prefix_space: false,
                trim_offsets: false,
                use_regex: false,
            },
            ByteLevelConfig {
                add_prefix_space: false,
                trim_offsets: false,
                use_regex: false,
            },
        ),
        TokenizerProfile::Synthetic => unreachable!(),
    };
    if post_processor != &PostProcessorKind::ByteLevel(post_expected)
        || decoder != &DecoderKind::ByteLevel(decoder_expected)
    {
        return Err(LoadError::Unsupported(format!(
            "ByteLevel post-processor/decoder differs from {profile:?}"
        )));
    }
    Ok(())
}

fn parse_post_processor(value: &serde_json::Value) -> Result<PostProcessorKind, LoadError> {
    let object = value
        .as_object()
        .ok_or_else(|| LoadError::Parse("post_processor must be an object".into()))?;
    match required_string(object, "type")? {
        "ByteLevel" => Ok(PostProcessorKind::ByteLevel(parse_byte_level(object)?)),
        other => Err(LoadError::Unsupported(format!(
            "post-processor type {other}"
        ))),
    }
}

fn parse_decoder(value: &serde_json::Value) -> Result<DecoderKind, LoadError> {
    let object = value
        .as_object()
        .ok_or_else(|| LoadError::Parse("decoder must be an object".into()))?;
    match required_string(object, "type")? {
        "ByteLevel" => Ok(DecoderKind::ByteLevel(parse_byte_level(object)?)),
        other => Err(LoadError::Unsupported(format!("decoder type {other}"))),
    }
}

fn parse_byte_level(
    object: &serde_json::Map<String, serde_json::Value>,
) -> Result<ByteLevelConfig, LoadError> {
    Ok(ByteLevelConfig {
        add_prefix_space: required_bool(object, "add_prefix_space")?,
        trim_offsets: required_bool(object, "trim_offsets")?,
        use_regex: required_bool(object, "use_regex")?,
    })
}

fn parse_split_behavior(value: &str) -> Result<SplitBehavior, LoadError> {
    match value {
        "Removed" => Ok(SplitBehavior::Removed),
        "Isolated" => Ok(SplitBehavior::Isolated),
        "MergedWithPrevious" => Ok(SplitBehavior::MergedWithPrevious),
        "MergedWithNext" => Ok(SplitBehavior::MergedWithNext),
        "Contiguous" => Ok(SplitBehavior::Contiguous),
        other => Err(LoadError::Unsupported(format!("Split behavior {other}"))),
    }
}

fn required<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<&'a serde_json::Value, LoadError> {
    object
        .get(field)
        .ok_or_else(|| LoadError::Parse(format!("missing field {field}")))
}

fn required_object<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<&'a serde_json::Map<String, serde_json::Value>, LoadError> {
    required(object, field)?
        .as_object()
        .ok_or_else(|| LoadError::Parse(format!("{field} must be an object")))
}

fn required_string<'a>(
    object: &'a serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<&'a str, LoadError> {
    required(object, field)?
        .as_str()
        .ok_or_else(|| LoadError::Parse(format!("{field} must be a string")))
}

fn require_string(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    expected: &str,
) -> Result<(), LoadError> {
    let actual = required_string(object, field)?;
    if actual == expected {
        Ok(())
    } else {
        Err(LoadError::Unsupported(format!(
            "{field}={actual}, expected {expected}"
        )))
    }
}

fn required_bool(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<bool, LoadError> {
    required(object, field)?
        .as_bool()
        .ok_or_else(|| LoadError::Parse(format!("{field} must be a boolean")))
}

fn optional_bool(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<bool>, LoadError> {
    match object.get(field) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(LoadError::Parse(format!("{field} must be boolean or null"))),
    }
}

fn optional_string(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<String>, LoadError> {
    match required(object, field)? {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::String(value) => Ok(Some(value.clone())),
        _ => Err(LoadError::Parse(format!("{field} must be string or null"))),
    }
}

fn optional_f32(
    object: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<f32>, LoadError> {
    match required(object, field)? {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::Number(value) => value
            .as_f64()
            .map(|value| Some(value as f32))
            .ok_or_else(|| LoadError::Parse(format!("{field} must be numeric or null"))),
        _ => Err(LoadError::Parse(format!("{field} must be numeric or null"))),
    }
}

fn as_token_id(value: &serde_json::Value, context: &str) -> Result<TokenId, LoadError> {
    let id = value
        .as_u64()
        .ok_or_else(|| LoadError::Parse(format!("{context} must be an unsigned integer")))?;
    TokenId::try_from(id).map_err(|_| LoadError::Parse(format!("{context} exceeds u32")))
}

fn parse_tiktoken(bytes: &[u8]) -> Result<Artifact, LoadError> {
    let mut vocab = Vocab::default();
    for line in bytes.split(|&byte| byte == b'\n') {
        let line = line.split(|&byte| byte == b'\r').next().unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let Some(space) = line.iter().position(|&byte| byte == b' ') else {
            return Err(LoadError::Parse("malformed tiktoken line".into()));
        };
        let token = base64_decode_table::b64decode(&line[..space])
            .map_err(|_| LoadError::Parse("invalid tiktoken base64".into()))?;
        vocab.add(Symbol::from_slice(&token), false);
    }
    if vocab.is_empty() {
        return Err(LoadError::Parse("no entries in .tiktoken file".into()));
    }
    Ok(Artifact {
        vocab,
        merges: Merges::default(),
        config: TokenizerConfig::default(),
        provenance: empty_provenance(ArtifactFormat::Tiktoken),
    })
}

fn empty_provenance(format: ArtifactFormat) -> Provenance {
    Provenance {
        format,
        format_version: String::new(),
        blake3: [0; 32],
        source_path: None,
    }
}

fn blake3(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

mod base64_decode_table {
    pub fn b64decode(input: &[u8]) -> Result<Vec<u8>, ()> {
        let mut output = Vec::with_capacity(input.len() * 3 / 4);
        let mut buffer = 0u32;
        let mut bits = 0u32;
        for &byte in input {
            let value = match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' => break,
                _ => return Err(()),
            } as u32;
            buffer = (buffer << 6) | value;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                output.push((buffer >> bits) as u8);
                buffer &= (1 << bits) - 1;
            }
        }
        Ok(output)
    }
}

use dstok::{Tokenizer, TokenizerProfile};
use dstok_model::loader::{load_deepseek_v41_flash_bytes, load_deepseek_v4_flash_path};
use dstok_model::ModelId;
use dstok_oracle::{HfTokenizersOracle, Oracle};
use proptest::prelude::*;
use std::sync::OnceLock;

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../fixtures/deepseek-v4.1-flash/tokenizer.json"
);

fn flash() -> &'static Tokenizer {
    static FLASH: OnceLock<Tokenizer> = OnceLock::new();
    FLASH.get_or_init(|| Tokenizer::from_file(PATH).unwrap())
}

fn check(text: &str) {
    static HF: OnceLock<HfTokenizersOracle> = OnceLock::new();
    let expected = HF
        .get_or_init(|| HfTokenizersOracle::from_file(PATH).unwrap())
        .encode(text);
    let tok = flash();
    let actual = tok.encode(text);
    assert_eq!(actual.ids, expected.ids, "{text:?}");
    assert_eq!(
        actual
            .offsets
            .iter()
            .map(|o| (o.start, o.end))
            .collect::<Vec<_>>(),
        expected.offsets
    );
    assert_eq!(tok.encode_ids(text), expected.ids);
    assert_eq!(tok.count(text), expected.ids.len());
    assert_eq!(tok.count_with_stats(text).0, expected.ids.len());
    assert_eq!(
        dstok_core::encode_to_ids(tok.artifact(), text),
        expected.ids
    );
}

#[test]
fn distinct_artifact_and_added_token_matchers() {
    let tok = flash();
    assert_eq!(tok.profile(), TokenizerProfile::DeepSeekV41Flash);
    assert_eq!(tok.artifact().config.family, ModelId::DeepSeekV41Flash);
    let mut bytes = std::fs::read(PATH).unwrap();
    assert_eq!(tok.artifact().provenance.format_version, "1.0");
    assert!(matches!(
        dstok_model::loader::load_bytes(&bytes, [0; 32], None),
        Err(dstok::LoadError::HashMismatch)
    ));
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(PATH.replace("tokenizer.json", "conformance.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["artifact"]["bytes"], bytes.len());
    assert_eq!(
        manifest["artifact"]["blake3"],
        blake3::hash(&bytes).to_hex().as_str()
    );
    let from_bytes = load_deepseek_v41_flash_bytes(&bytes).unwrap();
    assert_eq!(
        from_bytes.provenance.blake3,
        tok.artifact().provenance.blake3
    );
    bytes.pop();
    assert!(Tokenizer::from_bytes(&bytes).is_err());
    assert!(load_deepseek_v4_flash_path(PATH).is_err());
    let v4 = Tokenizer::from_file(PATH.replace("v4.1-flash", "v4-flash")).unwrap();
    let markers = "<｜System｜><｜deepseek_image｜><|place_holder_mm_span_0442|>";
    let old = "<｜place▁holder▁no▁799｜><｜image2｜><｜image｜>";
    let ids = [128799, 129264, 129279];
    assert_eq!(v4.encode_ids(old), ids);
    assert_ne!(v4.encode_ids(markers), ids);
    assert_eq!(tok.encode_ids(markers), ids);
    assert_ne!(tok.encode_ids(old), ids);
    assert_eq!(tok.encode(markers).specials, [false, false, true]);
    check(markers);
    check(old);
}

#[test]
fn repeated_and_colliding_pretokens_are_exact() {
    // More than four words with identical first and last four bytes
    // force a collision even after probing every candidate slot.
    let text = " abcdefghijk abcdxyzhijk abcdlmnhijk abcdabchijk abcdopqhijk abcdopqhijk".repeat(8);
    let (count, first) = flash().count_with_stats(&text);
    let (again, second) = flash().count_with_stats(&text);
    assert_eq!(count, again);
    assert_eq!(first.segment_misses, 1);
    if std::env::var_os("DSTOK_CACHE_MAX_BYTES").is_none() {
        assert!(first.hits > 0);
    }
    if std::env::var_os("DSTOK_SEGMENT_CACHE_MAX_BYTES").is_none() {
        assert_eq!(second.segment_hits, 1);
        assert_eq!(second.hits + second.misses, 0);
    }
    check(&text);
}

#[test]
fn rendered_prompts_and_parallel_paths() {
    for text in [
        "",
        "<｜begin▁of▁sentence｜><｜System｜>Answer.<｜User｜>中文123abc<｜Assistant｜><think>ok</think>",
        "prefix<｜System｜",
        "prefix<｜System｜>suffix",
        "<｜deepseek_image｜>\n<dsml:invoke name=\"tool\">a.b_c</dsml:invoke>",
        "a  12３٤５67?!abc!abc.École\t\r\n \u{b}  e\u{301}👩🏽‍💻一二・三\u{3099}龥龦",
        &"fn parse_123(x: i32) { /* 汉字 */ }\r\nabcdefghijk abcdefghxyz\n".repeat(100),
    ] {
        check(text);
        let artifact = flash().artifact();
        let ids = flash().encode_ids(text);
        assert_eq!(dstok_fast::encode_ids_only_parallel(artifact, text, 3), ids);
        assert_eq!(dstok_fast::count_parallel(artifact, text, 3), ids.len());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    #[test]
    fn matches_onig_and_hf(text in prop_oneof!["[\\x00-\\x7f]{0,256}", ".{0,128}"]) {
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        dstok_core::regex::for_each_deepseek_v4_flash_span(&text, |span| expected.push(span));
        dstok_core::regex::for_each_deepseek_v41_flash_span(&text, |span| actual.push(span));
        prop_assert_eq!(actual, expected);
        check(&text);
    }
}

#[test]
fn every_flash_single_token_shortcut_matches_ranked_bpe() {
    // HF ignore_merges is false. A vocabulary hit is only a valid shortcut
    // if normal ranked BPE produces that exact ID from its decoded bytes.
    let artifact = flash().artifact();
    assert!(!artifact.config.ignore_merges);
    for id in 0..artifact.vocab_size() as u32 {
        let symbol = artifact.vocab.token_of(id).unwrap();
        let ordinary = !artifact.vocab.added_map().contains_key(symbol);
        assert_eq!(ordinary, (3..128_000).contains(&id));
        if ordinary {
            let bytes = artifact.vocab.decode_id(id);
            assert_eq!(
                dstok_core::merge::whole_word_token(artifact, bytes),
                Some(id)
            );
            let (ids, lengths) = dstok_core::bpe_merge_pretoken(artifact, bytes);
            assert_eq!(ids.as_slice(), &[id], "unreachable token {id}");
            assert_eq!(lengths.as_slice(), &[bytes.len()]);
        }
    }
}

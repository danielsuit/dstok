use dstok_model::loader::{load_deepseek_v4_flash_path, load_qwen38_27b_path, load_supported_path};
use dstok_model::{Artifact, ModelId, TokenizerProfile};
use dstok_oracle::{HfTokenizersOracle, Oracle};
use proptest::prelude::*;
use std::sync::OnceLock;

fn fixture(profile: &str, relative: &str) -> String {
    format!(
        "{}/../fixtures/{profile}/{relative}",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn deepseek() -> (&'static Artifact, &'static HfTokenizersOracle) {
    static ARTIFACT: OnceLock<Artifact> = OnceLock::new();
    static HF: OnceLock<HfTokenizersOracle> = OnceLock::new();
    (
        ARTIFACT.get_or_init(|| {
            load_deepseek_v4_flash_path(fixture("deepseek-v4-flash", "tokenizer.json"))
                .expect("load pinned DeepSeek-V4-Flash artifact")
        }),
        HF.get_or_init(|| {
            HfTokenizersOracle::from_file(&fixture("deepseek-v4-flash", "tokenizer.json"))
                .expect("load DeepSeek HF oracle")
        }),
    )
}

fn qwen() -> (&'static Artifact, &'static HfTokenizersOracle) {
    static ARTIFACT: OnceLock<Artifact> = OnceLock::new();
    static HF: OnceLock<HfTokenizersOracle> = OnceLock::new();
    (
        ARTIFACT.get_or_init(|| {
            load_qwen38_27b_path(fixture("qwen3.8-27b", "tokenizer.json"))
                .expect("load pinned Qwen3.8-27B artifact")
        }),
        HF.get_or_init(|| {
            HfTokenizersOracle::from_file(&fixture("qwen3.8-27b", "tokenizer.json"))
                .expect("load Qwen HF oracle")
        }),
    )
}

fn assert_parity(artifact: &Artifact, hf: &HfTokenizersOracle, text: &str) {
    let expected = hf.encode(text);
    let core = dstok_core::encode(artifact, text);
    let fast = dstok_fast::encode(artifact, text);
    assert_eq!(core.ids, expected.ids, "core/HF IDs for {text:?}");
    assert_eq!(fast.ids, expected.ids, "fast/HF IDs for {text:?}");
    assert_eq!(
        core.offsets
            .iter()
            .map(|o| (o.start, o.end))
            .collect::<Vec<_>>(),
        expected.offsets,
        "core/HF offsets for {text:?}"
    );
    assert_eq!(fast.offsets, core.offsets, "fast/core offsets for {text:?}");
    assert_eq!(dstok_core::count(artifact, text), expected.ids.len());
    assert_eq!(dstok_fast::count(artifact, text), expected.ids.len());
    assert_eq!(
        dstok_fast::encode_ids_only_parallel(artifact, text, 4),
        expected.ids
    );
}

#[test]
fn loaders_select_distinct_profiles_and_reject_cross_profile_artifacts() {
    let deepseek_path = fixture("deepseek-v4-flash", "tokenizer.json");
    let qwen_path = fixture("qwen3.8-27b", "tokenizer.json");
    let deepseek = load_supported_path(&deepseek_path).expect("auto-detect DeepSeek");
    let qwen = load_supported_path(&qwen_path).expect("auto-detect Qwen");
    assert_eq!(deepseek.config.profile, TokenizerProfile::DeepSeekV4Flash);
    assert_eq!(deepseek.config.family, ModelId::DeepSeekV4Flash);
    assert_eq!(qwen.config.profile, TokenizerProfile::Qwen38_27B);
    assert_eq!(qwen.config.family, ModelId::Qwen38_27B);
    assert_eq!(
        dstok::Tokenizer::from_file(&deepseek_path)
            .expect("public DeepSeek loader")
            .profile(),
        TokenizerProfile::DeepSeekV4Flash
    );
    assert_eq!(
        dstok::Tokenizer::from_file(&qwen_path)
            .expect("public Qwen loader")
            .profile(),
        TokenizerProfile::Qwen38_27B
    );
    assert!(load_deepseek_v4_flash_path(&qwen_path).is_err());
    assert!(load_qwen38_27b_path(&deepseek_path).is_err());
}

#[test]
fn deepseek_v4_flash_matches_hf() {
    let (artifact, hf) = deepseek();
    for text in [
        "Hello, world!",
        "abc1234567def",
        "中文かなカナ mixed punctuation!!!Rust",
        "A👩🏽‍💻e\u{301}\r\n  tail",
        "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>",
        "<｜Assistant｜><think>reasoning</think>answer<｜end▁of▁sentence｜>",
        "<｜DSML｜>tool_calls><｜DSML｜>invoke",
    ] {
        assert_parity(artifact, hf, text);
    }
}

#[test]
fn qwen38_27b_matches_hf_including_nfc() {
    let (artifact, hf) = qwen();
    for text in [
        "Hello, world!",
        "abc1234567def",
        "中文かなカナ mixed punctuation!!!Rust",
        "A👩🏽‍💻e\u{301}\r\n  tail",
        "Å Å é e\u{301} 각 각",
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "<tool_call>{\"name\":\"search\"}</tool_call>",
    ] {
        assert_parity(artifact, hf, text);
    }
}

#[test]
fn upstream_chat_renderers_are_pinned_with_their_profiles() {
    let qwen_template = std::fs::read_to_string(fixture("qwen3.8-27b", "chat_template.jinja"))
        .expect("read Qwen chat template");
    let qwen_config: serde_json::Value = serde_json::from_slice(
        &std::fs::read(fixture("qwen3.8-27b", "tokenizer_config.json"))
            .expect("read Qwen tokenizer config"),
    )
    .expect("parse Qwen tokenizer config");
    assert_eq!(
        qwen_template,
        qwen_config["chat_template"]
            .as_str()
            .expect("embedded Qwen chat template")
            .trim_end_matches('\n')
    );

    let deepseek_renderer =
        std::fs::read_to_string(fixture("deepseek-v4-flash", "encoding_dsv4.py"))
            .expect("read DeepSeek official renderer");
    assert!(deepseek_renderer.contains("def encode_messages("));
    assert!(deepseek_renderer.contains("def merge_tool_messages("));
    assert!(deepseek_renderer.contains("<｜Assistant｜>"));

    let deepseek_0731_renderer =
        std::fs::read_to_string(fixture("deepseek-v4-flash", "encoding_dsv4_0731.py"))
            .expect("read DeepSeek 0731 official renderer");
    assert!(deepseek_0731_renderer.contains("def encode_messages("));
    assert!(deepseek_0731_renderer.contains("REASONING_EFFORT_PROMPTS"));
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        max_shrink_iters: 1024,
        ..ProptestConfig::default()
    })]

    #[test]
    fn arbitrary_unicode_matches_hf_for_both_new_profiles(text in "\\PC{0,256}") {
        let (deepseek_artifact, deepseek_hf) = deepseek();
        assert_parity(deepseek_artifact, deepseek_hf, &text);
        let (qwen_artifact, qwen_hf) = qwen();
        assert_parity(qwen_artifact, qwen_hf, &text);
    }
}

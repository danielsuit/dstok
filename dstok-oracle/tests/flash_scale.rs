//! Large-input count checks using the pinned tokenizer, including cache-free builds.
use dstok::Tokenizer;
use dstok_model::Truncation;
use proptest::prelude::*;
use std::sync::OnceLock;

fn flash() -> &'static Tokenizer {
    static TOK: OnceLock<Tokenizer> = OnceLock::new();
    TOK.get_or_init(|| {
        Tokenizer::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../fixtures/deepseek-v4.1-flash/tokenizer.json"
        ))
        .unwrap()
    })
}

#[test]
fn pinned_flash_boundaries_and_numeric_groups() {
    let artifact = flash().artifact();
    for marker in artifact.vocab.added_map().keys() {
        assert!(!marker.iter().any(u8::is_ascii_whitespace));
    }
    // Include every possible leading zero and all incomplete final groups.
    for width in 1..=3 {
        for number in 0..10usize.pow(width as u32) {
            let digits = format!("{number:0width$}");
            assert_eq!(
                dstok_core::bpe_merge_pretoken(artifact, digits.as_bytes())
                    .0
                    .len(),
                1,
                "{digits}"
            );
        }
    }
}

#[test]
fn flash_indexes_match_the_pinned_vocabulary_and_merge_map() {
    let artifact = flash().artifact();
    for id in 3..128_000 {
        let bytes = artifact.vocab.decode_id(id);
        if (2..=32).contains(&bytes.len()) {
            assert_eq!(artifact.vocab.flash_word(bytes), Some(id));
        }
    }
    for a in 0..=255 {
        let left = artifact.vocab.id_of_byte(a).unwrap();
        assert!((3..259).contains(&left));
        for b in 0..=255 {
            let right = artifact.vocab.id_of_byte(b).unwrap();
            let expected = artifact
                .merges
                .rank(left, right)
                .zip(artifact.merges.result_of(left, right));
            assert_eq!(artifact.merges.rule(left, right), expected);
        }
    }
}

#[test]
fn one_off_counts_skip_shared_entries_and_handle_worker_changes() {
    let tok = flash();
    let row = "UniqueLongOrdinaryWordForIndependentCountingChecks0123456789 abc   32\n";
    let text = row.repeat(1600);
    let expected = dstok_core::count(tok.artifact(), &text);
    std::thread::scope(|scope| {
        for threads in [0, 1, 2, 4, 8, 2] {
            let input = &text;
            scope.spawn(move || assert_eq!(tok.count_once(input, threads), expected));
        }
    });
    let (_, stats) = tok.count_with_stats(&text);
    assert_eq!(stats.segment_hits, 0);
    assert_eq!(stats.segment_misses, 1);
    assert!(stats.misses > 0);
    assert_eq!(tok.count_once("", 8), 0);
    assert_eq!(tok.count_once("<｜User｜><｜Assistant｜>", 8), 2);
}

#[test]
fn short_runs_and_packed_keys_match_independent_merges() {
    let tok = flash();
    let mut input = String::new();
    for width in 1..=33 {
        for n in 0..96 {
            let word: String = (0..width)
                .map(|i| char::from(b'a' + ((n * 17 + i * i + width * i) % 26) as u8))
                .collect();
            input.push_str(&format!("{word} 12{word}0{word}\n"));
        }
    }
    input.push_str(&"\0\0\0.\0\0\0\0.\0\0\0\0\0.\0\0\0\0\0\0.\0\0\0\0\0\0\0.".repeat(20));
    let expected = dstok_core::encode_to_ids(tok.artifact(), &input);
    assert_eq!(tok.encode_ids(&input), expected);
    assert_eq!(tok.count_once(&input, 8), expected.len());
    assert_eq!(tok.count_once(&input, 1), expected.len());
}

#[test]
fn worker_local_counts_survive_out_of_order_ranges() {
    let tok = flash();
    let mut text = String::new();
    for i in 0..32 {
        let marker = if i % 3 == 0 { "<｜User｜>" } else { "" };
        let suffix = ["中文", "x ", "!!", "x9", "０", "a\u{301}"][i % 6];
        text.push_str(marker);
        text.push_str(&format!(" name_{i:03}(x) {suffix}\r\n").repeat(650));
    }
    let expected = dstok_core::count(tok.artifact(), &text);
    for workers in [2, 4, 8] {
        for _ in 0..3 {
            assert_eq!(tok.count_once(&text, workers), expected);
        }
    }
}

#[test]
fn parallel_ids_match_core_in_order_and_truncate_globally() {
    let tok = flash();
    let mut text = String::new();
    for i in 0..1050 {
        text.push_str(&format!(
            "<｜User｜>{i} alpha_beta XyzAbc 漢字 e\u{301}🥑\r\n  <｜Assistant｜>fn action_{i}(x: u64) {{ x }}\n"
        ));
    }
    text.push_str(&"abcdefghijklmnop".repeat(20));
    let mut artifact = tok.artifact().clone();
    for recognize in [true, false] {
        artifact.config.split_specials = recognize;
        artifact.config.truncation = Truncation::None;
        let expected = dstok_core::encode_to_ids(&artifact, &text);
        assert_eq!(dstok_fast::encode_ids_only(&artifact, &text), expected);
        for threads in [1, 3, 8] {
            assert_eq!(
                dstok_fast::encode_ids_only_parallel(&artifact, &text, threads),
                expected
            );
        }
        let max_length = expected.len() / 2 + 1;
        artifact.config.truncation = Truncation::OnlyFirst { max_length };
        let mut out = vec![42];
        dstok_fast::encode_ids_only_into(&artifact, &text, &mut out);
        assert_eq!(out[0], 42);
        assert_eq!(out[1..], expected[..max_length]);
    }
}

#[test]
fn flash_parallel_counts_preserve_boundaries_and_global_truncation() {
    let tok = flash();
    let mut turns = String::new();
    for i in 0..20 {
        turns.push_str(&format!("<｜User｜>Question {i} <｜Assistant｜>"));
        turns.push_str(&"fn parse_123(x: i32) -> i32 { x + 5 }\r\n".repeat(320));
        turns.push_str(&format!("测试 {i}"));
    }
    let plain = " hello.!foo 1234567\n   bar αβ ９０12 一二\t\r\n".repeat(6200);
    let digits = "1234567890".repeat(15001);
    let mut large = "01prefix23prefix longer456prefix7890 x   2\n".repeat(15000);
    // Place a marker across the nominal search partition, surrounded by
    // non-ASCII text. It must be extracted exactly once.
    let mut marked = "a ".repeat(65534);
    marked.push_str("<｜User｜>你好<｜Assistant｜>done");
    marked.push_str(&" x".repeat(65536));
    for text in [&turns, &plain, &digits, &large, &marked] {
        assert!(text.len() > 128 * 1024);
        let expected = tok.encode_ids(text).len();
        assert_eq!(tok.count_once(text, 4), expected);
        tok.clear_caches();
        assert_eq!(tok.count_parallel(text, 4), expected);
        assert_eq!(tok.count_parallel(text, 2), expected);
        let (serial, stats) = tok.count_with_stats(text);
        assert_eq!(serial, expected);
        if (text == &plain || text == &large)
            && std::env::var_os("DSTOK_SEGMENT_CACHE_MAX_BYTES").is_none()
        {
            assert_eq!(stats.segment_hits, 1);
            assert_eq!(stats.segment_misses, 0);
        }
    }
    // Check the reverse direction too. Editing an interior byte must
    // invalidate the entry even when every block length is unchanged.
    tok.clear_caches();
    let before = tok.count(&large);
    assert_eq!(tok.count_parallel(&large, 4), before);
    large.replace_range(300_000..300_012, "000000000000");
    let expected = tok.encode_ids(&large).len();
    assert_ne!(before, expected);
    assert_eq!(tok.count_parallel(&large, 4), expected);

    let mut artifact = tok.artifact().clone();
    artifact.config.truncation = Truncation::OnlyFirst { max_length: 1234 };
    tok.clear_caches();
    assert_eq!(dstok_fast::count_parallel(&artifact, &turns, 4), 1234);
    assert_eq!(dstok_fast::count_parallel(&artifact, &plain, 4), 1234);
    assert_eq!(dstok_fast::count_once(&artifact, &turns, 4), 1234);
    artifact.config.truncation = Truncation::None;
    artifact.config.split_specials = false;
    let as_text = dstok_core::count(&artifact, &marked);
    assert_eq!(dstok_fast::count_once(&artifact, &marked, 4), as_text);
    assert_eq!(dstok_fast::count_parallel(&artifact, &marked, 4), as_text);
    assert_eq!(tok.count_parallel("", 8), 0);
    assert_eq!(tok.count_parallel("<｜User｜>", 0), 1);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(384))]
    #[test]
    fn repeated_numeric_boundaries_and_short_merges(
        word in "[a-zA-Z]{1,33}",
        tail in "[a-zA-Z]{1,12}",
        gap in "[ \t\r\n.!_]{0,8}",
        number in "[0-9]{1,16}",
    ) {
        // Exercise repeated prefixes with different endings and whitespace
        // that depends on the following numeric boundary.
        let row = format!("{word}{number}{word}{tail}{number}{word}{gap}{number}ababa");
        let mut text = row.repeat(1024usize.div_ceil(row.len()) + 1);
        let tok = flash();
        let expected = tok.encode_ids(&text).len();
        prop_assert_eq!(tok.count(&text), expected);
        prop_assert_eq!(tok.count_once(&text, 1), expected);
        text.insert_str(text.len() / 3, "９８α测试👩🏽‍💻e\u{301}");
        let expected = tok.encode_ids(&text).len();
        prop_assert_eq!(tok.count(&text), expected);
        prop_assert_eq!(tok.count_once(&text, 1), expected);
    }
}

#[test]
fn packed_rules_and_marker_prefilter_cover_the_entire_artifact() {
    let artifact = flash().artifact();
    let raw: serde_json::Value = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../fixtures/deepseek-v4.1-flash/tokenizer.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let vocab = &raw["model"]["vocab"];
    let id = |word: &str| vocab[word].as_u64().unwrap() as u32;
    let rules = raw["model"]["merges"].as_array().unwrap();
    assert_eq!(rules.len(), artifact.merges.len());
    for (rank, rule) in rules.iter().enumerate() {
        let (left, right) = rule.as_str().unwrap().split_once(' ').unwrap();
        let result = id(&format!("{left}{right}"));
        assert_eq!(
            artifact.merges.rule(id(left), id(right)),
            Some((rank as u32, result))
        );
    }

    let mut prompt = String::new();
    for marker in artifact.vocab.added_map().keys() {
        prompt.push_str("Vec<Node> <x <3 << ＡＢＣ ");
        prompt.push_str(std::str::from_utf8(marker).unwrap());
    }
    prompt.push_str(" <｜User｜<think></think><dsml:</dsml:｜DSML｜<|<");
    let expected: Vec<_> = dstok_core::split_specials(
        &artifact.vocab,
        prompt.as_bytes(),
        true,
        artifact.config.profile,
    )
    .into_iter()
    .filter_map(|piece| match piece {
        dstok_core::Segment::Special { span, .. } => Some(span),
        _ => None,
    })
    .collect();
    let actual: Vec<_> =
        dstok_core::special::deepseek_v41_added_spans(&artifact.vocab, prompt.as_bytes()).collect();
    assert_eq!(expected, actual);
    assert_eq!(
        flash().count_once(&prompt, 4),
        flash().encode_ids(&prompt).len()
    );
}

#[test]
fn numeric_pattern_reuse_respects_every_boundary() {
    let tok = flash();
    let prefix = "long repeated literal with the same prefix and punctuation ... ";
    let mut text = String::new();
    for i in 0..450 {
        text.push_str(prefix);
        text.push_str(&format!("{i:03}/007.203"));
    }
    for suffix in ["", "1", "12345", "９", ".foo", "\r\n", "<｜Assistant｜>"] {
        let input = format!("{text}{suffix}");
        let expected = tok.encode_ids(&input).len();
        assert_eq!(tok.count(&input), expected);
        assert_eq!(tok.count_once(&input, 4), expected);
    }
    let mut history = String::new();
    for replacement in ["123", "456", "4.6", "78 ", "++!", "987", "９"] {
        history.push_str("<｜User｜>");
        history.push_str(&text.replacen("203", replacement, 1));
    }
    let expected = tok.encode_ids(&history).len();
    assert_eq!(tok.count_once(&history, 1), expected);
    assert_eq!(tok.count_once(&history, 8), expected);
    assert_eq!(tok.count_parallel(&history, 4), expected);
}

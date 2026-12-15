# dstok-model

Strict artifact parsing and verification for [`dstok`](https://crates.io/crates/dstok).

Loads a Hugging Face tokenizer JSON, records every structural field that can
affect token IDs, and fails closed on unsupported normalizers, pre-tokenizers,
or BPE options. SHA-256 identifies each supported artifact for GLM-5.2,
DeepSeek-V4-Flash, DeepSeek-V4.1-Flash, and Qwen3.8-27B.

Most users should depend on the [`dstok`](https://crates.io/crates/dstok)
facade instead of this crate directly. The tokenizer JSON is not bundled;
supply it through your own model-asset pipeline.

Licensed under either Apache-2.0 or MIT, at your option.

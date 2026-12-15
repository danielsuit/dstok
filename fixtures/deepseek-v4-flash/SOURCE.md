# DeepSeek-V4-Flash tokenizer provenance

- Source repository: [`deepseek-ai/DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- Source revision: `60d8d70770c6776ff598c94bb586a859a38244f1`
- Tokenizer path: `tokenizer.json`
- Original official chat renderer path: `encoding/encoding_dsv4.py`
- Source license: MIT
- Tokenizer SHA-256: `8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf`
- Tokenizer size: 6,367,146 bytes
- Renderer SHA-256: `bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0`

The earlier 0731 release is `deepseek-ai/DeepSeek-V4-Flash-0731`. At its
pinned revision `7872f01b1d1fe23eabc4c98b48bffcef5a386062`, its tokenizer and
`tokenizer_config.json` are byte-identical to the original profile. Its updated
renderer is retained as `encoding_dsv4_0731.py` (SHA-256
`abc0d26120250dda0ae077dc64aa28836026e61e970854aaeb792445e6a0dde6`).

Neither official release publishes a Jinja chat template on its main branch.
Their Python renderers are the prompt-format sources of truth and are retained
verbatim; substituting a community Jinja template would weaken the conformance
guarantee.

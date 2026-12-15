# DeepSeek-V4.1-Flash tokenizer

The unmodified [tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)
comes from DeepSeek-V4.1-Flash-1214 under the [upstream MIT license](LICENSE).

All three official releases below use the same Git blob
`6a15814dd25c934028034531da744c689f87ff21` for `tokenizer.json`.

| Release | Verified revision |
| --- | --- |
| [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | `314113f8a7dadb388215396ba5fbee2c610a04d6` |
| [V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | `08c8657f02291e11b6f6b63e0e16014f8e748518` |
| [V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | `1589ebaad349c28fa53ee02584ff0b48c1728522` |

The digest and structural checks are recorded in [conformance.json](conformance.json).
The three Split patterns, byte mapping and BPE model match V4-Flash. Changes
to added tokens include `<｜System｜>` and `<｜deepseek_image｜>`. V4.1 uses
its own matcher and cache keys. This fixture covers already-rendered UTF-8
text only. Use the renderer for your specific release upstream.

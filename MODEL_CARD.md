# splitnet-qwen3.5-draft: Qwen3.5-0.8B tuned to draft for Qwen3.8-Flash-Next

Filled in at release from `reports/<run>/report.md`. Read the target's licence before the draft is made public.

| | |
|---|---|
| Base | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) at `2fc06364715b967f1860aea9cf38778875588b17`, Apache-2.0 |
| Target | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), the Q4_K_M of [bartowski/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) at `db3a185731e162be9ffa4d52d20d7509939e60e8`, Qwen Community License 1.0 |
| Vocabulary | the target's 248,320 ids, its `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` |
| What it is for | proposing tokens to Qwen3.8-Flash-Next in speculative decoding: llama.cpp (`--spec-type draft-simple -md`) or the mesh |
| Training | the text model, all weights, on the target's top-40 log-probs of about TODO M tokens it wrote (run TODO, manifest sha256 TODO); loss TODO, learning rate TODO |
| Not for | use as a chat model on its own: it was trained to match a larger model's distribution, not to be useful alone |

## Files

| File | sha256 |
|---|---|
| `draft-bf16.gguf` | TODO |
| `draft-Q8_0.gguf` | TODO |
| `draft-Q4_K_M.gguf` | TODO |
| `model.safetensors` (float32, with `config.json`) | TODO |

A model dir for the mesh is `draft-Q4_K_M.gguf` next to `config.json` and the target's tokenizer and template files
(`export/mesh-model/`).

## Results

Tokens per pass at γ = 4 on prompts training never saw (eval; transfer in brackets), from the run's report:

| | G, greedy | A, mesh default | C, mesh default |
|---|---|---|---|
| stock 0.8B | TODO | TODO | TODO |
| this draft | TODO | TODO | TODO |

llama.cpp on one machine, and the projection onto the mesh's ring: TODO from the report.

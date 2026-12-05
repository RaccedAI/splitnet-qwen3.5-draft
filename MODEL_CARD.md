---

license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:

- draft-model
- speculative-decoding
- distillation
datasets:
- allenai/WildChat-1M
- microsoft/orca-agentinstruct-1M-v1
- HuggingFaceH4/ultrachat_200k
- ise-uiuc/Magicoder-OSS-Instruct-75K
- OpenAssistant/oasst2
- AI-MO/NuminaMath-CoT
- nvidia/Nemotron-Post-Training-Dataset-v1
- HuggingFaceTB/smoltalk
- CohereLabs/aya_dataset
- openai/gsm8k
- databricks/databricks-dolly-15k
- FiscalNote/billsum
- gretelai/synthetic_text_to_sql
- neural-bridge/rag-dataset-12000

---

# Qwen3.8-Flash-Next-Draft-0.8B

A draft model for speculative decoding with [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
the 180B model. It is [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) fine-tuned to predict what
Flash-Next writes next: it was trained on Flash-Next's own next-token distributions over 22.2M tokens that
Flash-Next wrote in reply to 24 kinds of prompt.

As a draft it gets 2 to 3% more tokens out of each pass of the target than the stock 0.8B does on ordinary text,
and about 8% more when the target is thinking.


It has the target's vocabulary, tokenizer and chat template, so llama.cpp takes it as Flash-Next's draft as it is.
It is not a chat model and is not meant to be used alone. It is a community fine-tune, not a release by the Qwen
team.

## Use

With llama.cpp. The files are written by the converter of b12675 and need a build about that recent (b12110
cannot load them):

```sh
llama-server \
  -m Qwen3.8-Flash-Next-Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00004.gguf \
  -md Qwen3.8-Flash-Next-Draft-0.8B-Q4_K_M.gguf \
  --spec-type draft-simple --spec-draft-n-max 8 --spec-draft-p-min 0.9 --spec-draft-ngl all
```

The target here is the Q4_K_M of
[bartowski/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF), the file the draft
was trained against. `--spec-draft-n-max` is the most tokens drafted per pass. `--spec-draft-p-min` ends a draft
before the first token the draft gives less than that probability; without it llama.cpp drafts the full length
every time, which is what [Results](#results) counts, for 4 tokens, and what cost most time in [Speed](#speed).
Time it against the same command without `-md` and the four flags after it: on the machine in Speed llama.cpp ran
the target at 0.70 of its speed with this draft under these flags, and at half its speed with 4 tokens every time.

For other runtimes, `model.safetensors` with `config.json` loads in transformers as `Qwen3_5ForCausalLM`: the text
model in float32, without the base model's vision tower.

## Files

| File | Size | |
|---|---|---|
| `Qwen3.8-Flash-Next-Draft-0.8B-Q4_K_M.gguf` | 568 MB | 4-bit, the one to start with. Quantised with an importance matrix from 400,000 tokens of training prompts and Flash-Next's replies to them, and with the per-tensor precisions of bartowski's Q4_K_M of the base model |
| `Qwen3.8-Flash-Next-Draft-0.8B-Q8_0.gguf` | 812 MB | 8-bit: about 1% more tokens per pass than the 4-bit file |
| `Qwen3.8-Flash-Next-Draft-0.8B-BF16.gguf` | 1.52 GB | unquantised, for making other quantisations |
| `model.safetensors`, `config.json`, `generation_config.json` | 3.01 GB | the float32 weights, 752M parameters |
| `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` | 13 MB | Flash-Next's, unchanged |

## Results

**Tokens per pass** is what a draft is for. With 4 tokens drafted, each pass of the target yields the drafted
tokens it accepts and one of its own: between 1 and 5 tokens. The figures come from replaying a draft over replies
that Flash-Next wrote to held-out prompts. At every position the draft's most likely token is compared with the
token the target wrote, which is the rule llama.cpp's `draft-simple` applies. They are counted, not timed, with
one pass of the target for each draft; llama.cpp takes more than one for this target ([Speed](#speed)).

On 899 replies to prompts of all 24 kinds, which neither training nor the choice of this checkpoint saw:

| Draft file | Greedy | Temperature 1.0, top-p 0.95, top-k 20 | The same, thinking on | Temperature 0.7, top-p 0.8, top-k 20 |
|---|---|---|---|---|
| replies | 320 | 320 | 136 | 123 |
| stock Qwen3.5-0.8B, Q4_K_M ([bartowski's](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF)) | 2.826 | 2.667 | 2.402 | 2.843 |
| **this draft, Q4_K_M** | **2.908** (+2.9%) | **2.725** (+2.2%) | **2.587** (+7.7%) | **2.904** (+2.2%) |
| stock Qwen3.5-0.8B, Q8_0 (converted here) | 2.864 | 2.696 | 2.423 | 2.873 |
| **this draft, Q8_0** | **2.938** (+2.6%) | **2.751** (+2.0%) | **2.617** (+8.0%) | **2.932** (+2.1%) |

A gain is against the stock file of the same precision, in the row above it. Its 95% interval is ±0.3 to ±0.6
points, and ±0.9 with thinking. The BF16 file and the float32 weights score as the Q8_0 file does.

- **In a live server.** Serving Flash-Next with this draft, 4 tokens drafted every time, llama-server b12675
accepted 49.8% of the 35,536 tokens the draft proposed over 96 held-out prompts. Replay of the replies it wrote,
taken through the server's own loop, gives 49.9%, and no sampler setting differs by more than 0.4 points. With
drafts of up to 8 tokens that end where the draft is less than 90% sure, the server accepted 91.1% of the 17,904
it proposed (replay: 92.1%); the stock draft under the same flags proposed 14,867 and had 94.8% accepted. So the
counts here hold in a live server; what llama.cpp makes of them is in [Speed](#speed).
- **Other held-out text.** On a second set of replies to six of the kinds, the Q4_K_M file is 2.7% above
bartowski's stock file with greedy decoding and the default sampler taken together (398 replies), and 7.3% above
with thinking (230). On news summaries from
[CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail), a source that is not in training, it is
2.5% above (400 replies) and 9.2% above with thinking (70).
- **A task it never saw.** On answers to questions about a table
([WikiTableQuestions](https://huggingface.co/datasets/bentrevett/wikitablequestions)) the float32 weights gain
0.9% over the stock weights (0.5 to 1.3; 300 replies). The stock draft already yields 3.9 tokens per pass
there. With thinking the gain is 9.7% (46 replies).
- **By kind of prompt**, float32 weights against stock weights: from +1% on competition maths and on editing a
supplied text to +10% on rewriting under a system prompt. SQL (+6.3%), summaries of bills (+5.9%), tool calls
(+5.1%) and answers held to a format (+4.8%) gain most after that. A kind has 20 to 82 replies, so its own
figure is rough.
- **What four bits cost.** As Q4_K_M the draft yields 1.0% fewer tokens per pass than its float32 weights. Q8_0
and BF16 lose nothing.
- **A larger draft may serve you better.** On the same replies the stock Qwen3.5-2B, with no training, yields 8.5%
more tokens per pass than the stock 0.8B, and 5.8% more with thinking, where this draft has 7.9%. It has two and
a half times the weights; its speed as a draft was not measured.

## Speed

Timed with Flash-Next on one rented machine with a single card: an RTX 4090 (24 GB) and a share of 31 threads of
an EPYC 9534, one request at a time, llama.cpp b12675 built for CUDA. llama.cpp placed the layers by itself: all
48 on the card, with the experts of 37 of them and part of one more, 62 GB of the file's 120, left in system
memory. `-t 24`, and the draft flags as in [Use](#use). The prompts are 96 of the held-out test prompts, one of
each of the 24 kinds under each sampler setting, and replies are cut at 512 tokens. The draft's length and
threshold were chosen beforehand on 18 other test prompts. Tokens per second while generating:

|                                                                                                                                    | Greedy   | Temperature 1.0, top-p 0.95, top-k 20 | The same, thinking on | Temperature 0.7, top-p 0.8, top-k 20 |
| ---------------------------------------------------------------------------------------------------------------------------------- | -------- | ------------------------------------- | --------------------- | ------------------------------------ |
| stock Qwen3.5-0.8B, Q4_K_M ([bartowski's](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF)), up to 8 tokens, threshold 0.9 | 39.8     | 39.4                                  | 38.7                  | 41.1                                 |
| **this draft, Q4_K_M, up to 8 tokens, threshold 0.9**                                                                              | **42.4** | **40.8**                              | **41.2**              | **42.8**                             |
| this draft, Q4_K_M, 4 tokens every time                                                                                            | 31.0     | 30.4                                  | 28.9                  | 32.2                                 |
| the target's own MTP head, 3 tokens drafted                                                                                        | 75.0     | 69.0                                  | 68.2                  | 72.4                                 |

- **Where a separate draft can pay** is a runtime that takes back the rejected part of a draft without saving and
restoring the target's state, serving a target whose pass costs far more than a draft step. On these two
machines a pass took 17 and 13 ms. A target split over several machines, and several requests at once, were
not timed.

## Training

| | |
|---|---|
| Base | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) at `2fc06364715b967f1860aea9cf38778875588b17`: the text model, 24 layers (18 Gated DeltaNet, 6 attention), 752M parameters |
| Teacher | the Q4_K_M of [bartowski/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) at `db3a185731e162be9ffa4d52d20d7509939e60e8`, served by llama.cpp b12675 |
| Recorded | 37,250 replies of at most 1,024 tokens, 22.2M written tokens, each with the teacher's 40 most likely tokens and their log-probabilities |
| Sampler of the replies, by tokens | 43% at temperature 1.0, top-p 0.95, top-k 20 (the target's defaults); 39% the same with thinking on, at reasoning effort low, medium or xhigh; 9% greedy; 9% at temperature 0.7, top-p 0.8, top-k 20 |
| Loss | at each position, between the distribution the target's sampler draws from (its top 20 at the reply's temperature and top-p; its top token on greedy replies) and the draft's: a mix of KL divergence and total variation that moves from the first to the second as the two come to agree ([LK loss](https://arxiv.org/abs/2602.23881), η = 3) |
| Optimisation | every weight but the embedding table, which is tied to the output layer. AdamW at 2e-6 after 100 warm-up steps, on a cosine to zero; weight decay 0.01; 5,033 steps of about 4,400 loss positions; one pass over the text; bf16 autocast over float32 weights |
| Published weights | a running average (0.999) of the trained weights at the last step |
| Hardware | one RTX 5090 for 79 minutes |

Runs with a second loss and with learning rates of 1e-6 and 4e-6 ended within 0.1 points of this one on the test
replies. A doubling of the training text was worth about 0.3 points of tokens per pass, so more text of these
kinds would add little.

### Prompts

The prompts come from public datasets. Only the prompt is taken; a dataset's answers are used only as the earlier
turns of a multi-turn prompt. Every reply was written by Flash-Next. About a quarter of the prompts are not in
English. No recorded text is published here.

| Dataset | What is taken | Licence | Share of tokens |
|---|---|---|---|
| [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) | real user prompts in English and 12 other languages; rows flagged as toxic or redacted are left out | ODC-BY-1.0 | 25.7% |
| [microsoft/orca-agentinstruct-1M-v1](https://huggingface.co/datasets/microsoft/orca-agentinstruct-1M-v1) | code tasks, creative writing, logic puzzles, questions over a text, text editing | CDLA-Permissive-2.0 | 18.7% |
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | first user turn | MIT | 10.3% |
| [ise-uiuc/Magicoder-OSS-Instruct-75K](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) | coding problems | MIT | 8.3% |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | first message of a thread | Apache-2.0 | 7.4% |
| [AI-MO/NuminaMath-CoT](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) | competition maths problems | Apache-2.0 | 6.2% |
| [nvidia/Nemotron-Post-Training-Dataset-v1](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) | science questions; first user turns with a tool list | CC-BY-4.0 | 6.2% |
| [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | chats under a system prompt, format constraints, rewriting | Apache-2.0 | 3.6% |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | prompts in 67 languages | Apache-2.0 | 3.6% |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | maths word problems | MIT | 3.2% |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | instructions, some with a context | CC-BY-SA-3.0 | 2.8% |
| [FiscalNote/billsum](https://huggingface.co/datasets/FiscalNote/billsum) | US bills to summarise | CC0-1.0 | 2.1% |
| [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) | a schema and a question | Apache-2.0 | 1.1% |
| [neural-bridge/rag-dataset-12000](https://huggingface.co/datasets/neural-bridge/rag-dataset-12000) | a document and a question | Apache-2.0 | 0.6% |

smoltalk's card carries no licence tag. Its text gives Apache-2.0 for two of the subsets used and refers the
third to its source, SystemChat-2.0, whose card says Apache-2.0.

## Limits

- **Two live runs, one runtime.** It was served next to Flash-Next on two rented machines ([Speed](#speed)), in
llama.cpp b12675, and in v1.1.1 on the four-GPU one: the Q4_K_M files of both models, one request at a time,
96 prompts. Those runs bear out the share of drafted tokens accepted. Neither made the target faster. The
figures in [Results](#results) are from replay.
- **One target file.** The teacher was the Q4_K_M at the revision above. Acceptance against other quantisations
of Flash-Next, or its full-precision weights, was not measured.
- **Not a model for use alone.** Training matched a larger model's distribution, and nothing was done to keep or
test its quality as an assistant.
- **Output can differ with a draft.** In llama.cpp, greedy text decoded with a draft is not always identical to
greedy text decoded without one for this model family: verifying several positions in a batch does not
reproduce one-token decoding exactly. That is not particular to this draft: on the one-card machine, 20 of 24
greedy replies of up to 512 tokens differed from the no-draft run's with this draft, 20 with the stock draft
and 20 with the MTP head.
- **Text only**, replies of up to 1,024 tokens and prompts of up to 3,000.

## Licence

This repository is released under the [Qwen Community License 1.0](LICENSE), the licence of Qwen3.8-Flash-Next.
The weights were trained on that model's outputs, and the tokenizer files and chat template here, which the GGUF
files also carry, are copied unchanged from
[its repository](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) at
`812d96e10a0dd82b69d749e68693698cf6c36daa`. Its second condition concerns you if you run a model-as-a-service or
AI work assistant business: commercial use then needs a separate licence from Qwen.

The weights are a fine-tune of Qwen3.5-0.8B, which is under Apache-2.0
([LICENSE-Qwen3.5-0.8B](LICENSE-Qwen3.5-0.8B)). Changes to it: every weight but the embedding table was
fine-tuned, and the vision tower was removed.

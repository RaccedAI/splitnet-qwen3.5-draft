# flash-3: prompt sources

Manifest `runs/flash-3/manifest/prompts.jsonl` from [`configs/prompts.flash3.yaml`](../../configs/prompts.flash3.yaml):
102,620 lines, sha256 `0009b14d077985584964471dcc6d591ccb01651c0b7989ec624a09cf5bb25f37`. Prompts: train 100,000,
eval 480 (the new sources only), test 320 (every train source), transfer 150. Lines (prompt × profile): train 100,000,
eval 1,321, test 899, transfer 400. The numbers below are in [`manifest.json`](manifest.json).

Revisions, licences and gating were read from the Hub API and the dataset cards on 2026-12-03. Every source is
ungated, stored as Parquet, and loads without a loader script. Only the prompt is taken; the dataset's answers are
used only as earlier turns of a multi-turn prompt. "Available" counts the rows that pass the filters and give a
prompt, in the pinned shards, before the 3,000-token limit and de-duplication. Tokens are the prompt rendered with
the target's chat template, thinking off. The system and multi-turn columns are shares of the source's prompts.
Within one source, train lines are spread evenly over a column's values where one is named (`stratify`).

| source | repo @ revision | licence | prompt, and how it is taken | available | train | eval | test | transfer | tokens median / p95 | system | multi-turn | languages |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ultrachat` | HuggingFaceH4/ultrachat_200k @ `8049631c405ae6576f93f445c6b8166f76f5505a` | MIT | first user turn | 207,865 | 7,000 | – | 22 | – | 100 / 786 | 0 | 0 | en |
| `oasst2` | OpenAssistant/oasst2 @ `179dd21fc55192153d94adb0e0ce8f69e222bf75` | Apache-2.0 | first message of a thread | 13,162 | 5,000 | – | 16 | – | 30 / 92 | 0 | 0 | en 40%, es 31%, ru, zh, de |
| `dolly` | databricks/databricks-dolly-15k @ `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC-BY-SA-3.0 | instruction, after its context if any | 15,011 | 3,000 | – | 10 | – | 28 / 402 | 0 | 0 | en |
| `magicoder` | ise-uiuc/Magicoder-OSS-Instruct-75K @ `5f839b1f368a76b161028bb9edff055db34022b2` | MIT | coding problem | 75,197 | 7,000 | – | 22 | – | 269 / 466 | 0 | 0 | en |
| `gsm8k` | openai/gsm8k (main) @ `740312add88f781978c0658806c59bc2815b9866` | MIT | maths word problem | 7,473 | 5,000 | – | 16 | – | 67 / 112 | 0 | 0 | en |
| `aya` | CohereLabs/aya_dataset @ `f9ea04583f02a8f86404ff6c58bf75fe637df8a2` | Apache-2.0 | non-English prompt | 198,418 | 3,000 | – | 10 | – | 39 / 322 | 0 | 0 | 67 languages, none over 8% |
| `wildchat_en` | allenai/WildChat-1M @ `7d6490e462285cf85d91eabea0f9a954fbddcd1f` (all 14 shards) | ODC-BY-1.0 | real ChatGPT traffic, English; not redacted, not toxic; 30% of multi-turn conversations cut at the 2nd or 3rd user turn | 473,202 | 6,000 | 41 | 19 | – | 149 / 1,266 | 0 | 0.09 | en |
| `wildchat_east` | same | ODC-BY-1.0 | same, Chinese, Japanese, Korean, Vietnamese; by language | 130,299 | 6,000 | 41 | 19 | – | 43 / 946 | 0 | 0.17 | zh, ja, vi, ko about 1,500 each |
| `wildchat_west` | same | ODC-BY-1.0 | same, Spanish, French, Portuguese, Italian; by language | 62,526 | 6,000 | 41 | 19 | – | 46 / 1,143 | 0 | 0.15 | fr, es, pt, it about 1,500 each |
| `wildchat_mid` | same | ODC-BY-1.0 | same, Russian, German, Arabic, Turkish; by language | 121,771 | 6,000 | 41 | 19 | – | 75 / 2,726 | 0 | 0.14 | ru, ar, de, tr about 1,500 each |
| `nemotron_tool` | nvidia/Nemotron-Post-Training-Dataset-v1 @ `74e23eb6f830fef4a9e96a92f6f6262214cbb9a8` (tool shards 0, 6, 12) | CC-BY-4.0 | first user turn, with the row's tool list in the system message, written as the chat template writes `tools` | 71,551 | 5,000 | 34 | 16 | – | 680 / 1,887 | 1.00 | 0 | en |
| `nemotron_stem` | same (stem shards 0, 220, 440, 659) | CC-BY-4.0 | science question, mostly multiple choice | 125,225 | 4,500 | 31 | 14 | – | 188 / 420 | 0 | 0 | en |
| `agentinstruct_code` | microsoft/orca-agentinstruct-1M-v1 @ `86d609183249ff8037eae33d76ebca3af9390ea8` (code_) | CDLA-Permissive-2.0 | code task in many languages: trace, debug, edit, explain | 100,000 | 4,500 | 31 | 14 | – | 444 / 1,301 | 0 | 0 | en (fenced code most often Python, PHP, C++, Rust, Java, Scala, JS, Ruby, Haskell, Go) |
| `text_to_sql` | gretelai/synthetic_text_to_sql @ `740ab236e64503fba51be1101df7a1be83bf455d` | Apache-2.0 | one of 4 instructions + schema and data + question; even over SQL complexity | 100,000 | 3,000 | 21 | 10 | – | 142 / 267 | 0 | 0 | en |
| `numinamath` | AI-MO/NuminaMath-CoT @ `9d8d210c9f6a36c8f3cd84045668c9b7800ef517` (shard 0) | Apache-2.0 | competition maths problem; gsm8k and orca_math rows left out; even over its sources (olympiads, AMC/AIME, AoPS, MATH, cn_k12, synthetic) | 139,774 | 5,000 | 34 | 16 | – | 99 / 217 | 0 | 0 | en |
| `agentinstruct_logic` | orca-agentinstruct (brain_teaser, analytical_reasoning) | CDLA-Permissive-2.0 | logic puzzle or reasoning task | 75,000 | 2,500 | 17 | 8 | – | 195 / 560 | 0.12 | 0 | en |
| `agentinstruct_rc` | orca-agentinstruct (rc) | CDLA-Permissive-2.0 | questions over a supplied web text | 50,000 | 3,000 | 21 | 10 | – | 822 / 1,719 | 0.50 | 0 | en |
| `rag12000` | neural-bridge/rag-dataset-12000 @ `586c0d0ddeb022fccd909c7b415cc2ca8660baa4` (train) | Apache-2.0 | one of 3 instructions + document + question | 9,598 | 2,500 | 17 | 8 | – | 816 / 1,424 | 0 | 0 | en |
| `billsum` | FiscalNote/billsum @ `3d8510441c06a3d9dfb32eb0d7f80151730bcc4f` (train) | CC0-1.0 | one of 4 summarising instructions + a US bill | 18,949 | 2,500 | 17 | 8 | – | 1,761 / 2,845 | 0 | 0 | en |
| `systemchats` | HuggingFaceTB/smoltalk @ `5feaf2fd3ffca7c237fc38d1861bc30365d48ffa` (systemchats-30k) | Apache-2.0 † | system prompt (persona, rule) + first user turn; 30% cut at the 2nd or 3rd | 34,133 | 3,000 | 21 | 10 | – | 58 / 425 | 1.00 | 0.17 | en |
| `smol_constraints` | smoltalk (smol-constraints) | Apache-2.0 † | instruction with format constraints (IFEval-like) | 34,424 | 2,500 | 17 | 8 | – | 77 / 147 | 0 | 0 | en |
| `smol_rewrite` | smoltalk (smol-rewrite) | Apache-2.0 † | rewriting system prompt + text | 53,342 | 2,500 | 17 | 8 | – | 179 / 319 | 1.00 | 0 | en |
| `agentinstruct_creative` | orca-agentinstruct (creative_content) | CDLA-Permissive-2.0 | creative and professional writing task | 50,000 | 3,000 | 21 | 10 | – | 266 / 594 | 0 | 0 | en |
| `agentinstruct_edit` | orca-agentinstruct (text_modification) | CDLA-Permissive-2.0 | edit, restyle, translate or annotate a supplied text | 50,000 | 2,500 | 17 | 8 | – | 998 / 1,524 | 0 | 0 | en (some ask for a translation) |
| `wikitablequestions` (transfer) | bentrevett/wikitablequestions @ `4e4db6979e08a2fd0f0f614befaf871cae9e7b1a` (train) | CC-BY-4.0 ‡ | one of 3 instructions + a Wikipedia table as JSON + question | 11,321 | – | – | – | 150 | 607 / 1,908 | 0 | 0 | en |

† The smoltalk card has no licence in its metadata. Its text says the new subsets (smol-constraints, smol-rewrite) are
Apache-2.0 and refers the others to their originals: systemchats-30k comes from SystemChat-2.0
(cognitivecomputations), whose card says Apache-2.0. ‡ The original WikiTableQuestions release is CC-BY-SA-4.0. Its
tables come from Wikipedia (CC-BY-SA). Neither is NC or ND.

**Train mix.** The six flash-1 sources have 30%. Real user traffic has 24% (WildChat: 6% English, 18% in 12 languages).
Code is 7.5% new plus magicoder's 7%; maths and logic 7.5% new plus gsm8k's 5%. Long inputs are 8%. Tool calling is 5%,
STEM 4.5%. System prompts, constraints, rewriting, editing and creative writing are 13.5%. Every new source has
between 2.5% and 6%. Profiles of the train lines: mesh-default 45,065, thinking 34,879, greedy 10,072,
card-instruct 9,984.

**Languages.** 24.0% of train lines are not English. Each of the 12 target languages has 1.46% to 3.1%: es 3,137,
ru 2,051, zh 1,856, pt 1,762, fr 1,691, ar 1,673, vi 1,631, ja 1,622, de 1,608, it 1,478, ko 1,476, tr 1,457. aya
spreads its 3% over about 65 more. Vietnamese replaces Hindi, which WildChat-1M has too little of.

**Exclusion and de-duplication.** No train prompt equals, after whitespace and case normalisation, a prompt of flash-1's
eval or transfer lines. No eval, test or transfer prompt equals one of those or one of flash-1's first 4,000 train
lines. No prompt appears twice in the manifest. A prompt's text is the text of all its messages.

**The transfer source.** The task is to answer a question about a table given as JSON. No train source has it; agentinstruct's
struct2text and text_extraction subsets were left out for that reason. cnn_dailymail is not in this manifest: its
transfer rollouts exist in flash-1. `billsum` and the summarising instructions now put document summarisation in
train, so cnn_dailymail no longer measures an unseen task family.

## Candidates left out

| candidate | why |
|---|---|
| nvidia/Nemotron-Post-Training-Dataset-v2 (CC-BY-4.0) | gated: **needs the user's acceptance**. v1 (ungated) used instead; v1 has no multilingual split |
| BAAI/Infinity-Instruct (CC-BY-SA-4.0) | gated: **needs the user's acceptance** |
| Salesforce/xlam-function-calling-60k (CC-BY-4.0) | gated: **needs the user's acceptance**. Also smoltalk's apigen-80k, a copy of it, left out for that reason |
| lmsys/lmsys-chat-1m | gated: **needs the user's acceptance**. lightblue/tagengo-gpt4 (Apache-2.0) left out: its prompts come from it |
| mlabonne/open-perfectblend (Apache-2.0) | a blend of other datasets (UltraChat, MetaMath and others): duplicates sources here |
| allenai/tulu-3-sft-mixture (ODC-BY) | a mixture whose subsets carry their own licences, some NC |
| HuggingFaceTB/smoltalk2 | no licence in its metadata; overlaps smoltalk |
| allenai/WildChat-4.8M (ODC-BY) | usable; WildChat-1M already gives every language needed |
| NousResearch/hermes-function-calling-v1, glaiveai/glaive-function-calling-v2, Team-ACE/ToolACE, nvidia/When2Call | JSON files, not Parquet |
| m-a-p/CodeFeedback-Filtered-Instruction, m-a-p/Code-Feedback, ise-uiuc/Magicoder-Evol-Instruct-110K, theblackcat102/evol-codealpaca-v1 | JSONL, not Parquet |
| bigcode/commitpackft (MIT) | loader script |
| nvidia/OpenCodeInstruct, bigcode/self-oss-instruct-sc2-exec-filter-50k | Python generation: duplicates magicoder's kind |
| nuprl/CanItEdit (MIT) | too small (about 100 rows) |
| nvidia/OpenMathInstruct-2 (CC-BY-4.0) | mostly augmented GSM8K and MATH; NuminaMath covers competition maths |
| FreedomIntelligence/medical-o1-reasoning-SFT, Josephgflowers/Finance-Instruct-500k, llamafactory/alpaca_gpt4_zh, Open-Orca/SlimOrca, cognitivecomputations/SystemChat-2.0 | JSON, not Parquet |
| TIGER-Lab/WebInstructSub (Apache-2.0) | questions scraped from sites with their own terms; licence of the content unclear |
| knkarthick/dialogsum, huuuyeah/meetingbank, tasksource/tabmwp | CC-BY-NC-SA |
| HuggingFaceH4/no_robots, facebook/natural_reasoning, Salesforce/APIGen-MT-5k | CC-BY-NC-4.0 |
| Helsinki-NLP/opus-100 | licence "unknown" |
| ccdv/govreport-summarization, ccdv/pubmed-summarization, THUDM/LongAlign-10k | no licence on the card |
| launch/gov_report, Stanford/wikitablequestions, wenhu/tab_fact, ibm-research/finqa, GEM/e2e_nlg, google-research-datasets/totto | loader script (GEM/web_nlg also NC) |
| qiaojin/PubMedQA (MIT), TIGER-Lab/MMLU-Pro (MIT), pszemraj/qmsum-cleaned (Apache-2.0) | considered for transfer; overlap RAG reading, STEM multiple choice and summarising in train |
| CohereLabs/aya_collection_language_split (Apache-2.0) | templated translations of English tasks; WildChat gives real non-English prompts |

## Gaps

- No dedicated translation source. Translation requests come in through WildChat and agentinstruct_edit.
- Medicine, law and finance appear only through nemotron_stem (science), billsum (legislation) and WildChat. No ungated
  Parquet domain set passed the checks.
- Hindi is missing from the 12 languages: WildChat-1M has too little of it.

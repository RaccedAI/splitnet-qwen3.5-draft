# splitnet-qwen3.5-draft

The code of [the draft-model plan](https://github.com/RaccedAI/splitmeshai/pull/1) (`docs/DRAFT-PLAN.md` in
splitmeshai): fine-tune Qwen3.5-0.8B to predict what Qwen3.8-Flash-Next writes next, measure what that buys the mesh
against running without a draft, and bring the data and the model home before the rented machines are destroyed.
Section numbers below are the plan's.

Stages 0 to 3 are done: the code, its tests, G0, the rehearsal on a rented GPU (G1 passes) and the pilot on the 180B
model (G2 passes; of G3, (a) fails and (b) passes). Stage 4, the full run, has not started.

## Layout

```
versions.env        llama.cpp tag, image, every model repo with its revision (datasets: configs/prompts.yaml)
pyproject.toml      uv.lock pins the Python packages; extras: prompts (datasets), train (torch, transformers)
configs/            prompts.yaml (sources, splits, profiles), run.pilot/full.yaml (teacher), train.yaml, bench.yaml
draftkit/
  sampler.py        port of internal/sample: PCG, TopK, Pick; dist() for replay; rule C's coupled draw
  replay.py         level 1: acceptance per position under rules G, A, B, C, and passes from them, exact
  losses.py         KL + TVD on the teacher's top 40 plus a tail bucket (section 4.3, as printed); served_loss, the
                    same on what the mesh's sampler draws from, for rules B and C
  shards.py         the Parquet schema of section 4.2, atomic writes, readers
  prompts.py        the prompt manifest: pinned sources, splits, profiles, seeds; its sha256 names the run
  render.py         messages to ids with the target's chat template and tokenizer (the mesh's model dir)
  teacher.py        rollouts from llama-server (or vLLM, train shards only), the recorder's checks, calibration
  train.py          the fine-tune, the pilot's sweep and learning curve, checkpoints scored by replay
  export.py         checkpoint to GGUF bf16, Q8_0, Q4_K_M with the target's tokenizer files; G4's checks
  bench.py          level 2: llama-server started per configuration, with and without each draft
  meshtrace.py      level 3's measurements: T_ring(k) and the draft step, from the mesh's trace chunks
  project.py        level 3: replayed tokens per pass and measured times to tokens per second on the ring
  report.py         reports/<run>/report.md from the raw files of a run
infra/              vast.sh (by label only), bootstrap_teacher.sh, bootstrap_trainer.sh, fetch.sh (the GGUFs, in ranges
                    over many connections), sync_pull.sh, collect.sh, rehearse.sh (stage 1 on its machine), pilot.sh
                    (stages 2 and 3 on theirs), release.sh, publish.sh (the folder that goes to Hugging Face, with
                    MODEL_CARD.md as its README: checked, not uploaded)
tests/              sampler against Go vectors, replay against a live loop, losses, shards, rendering, projection,
                    train and replay end to end on a tiny Qwen3.5, collect.sh, release.sh and vast.sh destroy on a
                    made-up run, fetch.sh against a made-up curl
runs/               gitignored: one directory per run, pulled from the machines
reports/            committed: one report per run
```

## Setup (the trusted machine)

```sh
uv sync --extra prompts --extra train
uv run pytest                      # 40 tests; test_render needs ../splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M
```

`tests/gen_vectors.sh` regenerates the sampler's vectors from splitmeshai's own `internal/sample` (it overlays a test
file with `go test -overlay`, so that checkout is not changed).

## A run

The trusted machine holds the vast.ai key and the SSH key; no credential that can write anywhere leaves it. `$RUN`
names the run (lowercase, digits, `-`).

**Stage 0, here.** Build the manifest (downloads the pinned datasets) and look at its counts:

```sh
uv run draftkit prompts build configs/prompts.yaml --out runs/$RUN/manifest/prompts.jsonl \
  --model-dir ../splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M
```

Your own prompts go in `prompts/own/*.jsonl` (one `{"messages": [...]}` per line) before this, or not at all.

**Stage 1, the rehearsal.** `infra/vast.sh rent rehearsal $RUN` rents one 24 GB GPU and sets up both roles with
Qwen3.5-4B as the target. `infra/rehearse.sh` then runs stages 2 to 6 on it at 1% (`--tokens 2e4`,
`configs/train.rehearsal.yaml`, `configs/bench.rehearsal.yaml`), and stages 7 and 8 below finish it. G1 wants the
server's accepted share within 5 points of replay's prediction for the same requests: the report's level 2 table sets
them side by side. The rehearsal pulled about 8 GB when checkpoints were bf16. They are float32 now, 3 GB each (a
sweep keeps 13, the final run its own 10), so the full run pulls about 80 GB and the trusted machine needs that much
free disk.

**Stages 2 to 6.** From the trusted machine:

```sh
infra/vast.sh rent teacher $RUN          # shows the offer and price, asks, rents, ships code + manifest, bootstraps
infra/sync_pull.sh $RUN &                # every 15 minutes, for the whole run
infra/vast.sh ssh $RUN teacher           # then, on the teacher, in /workspace/draft:
```

On the teacher (`uv run` in `/workspace/draft`; the server is up at 127.0.0.1:8080 with 32 slots when the bootstrap
log ends):

```sh
draftkit vocab-check /workspace/models/target/Qwen3.8-Flash-Next-Q4_K_M/*-00001-of-00004.gguf \
  /workspace/models/stock/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf                                 # G0 on the downloaded files
draftkit teacher calibrate --slots 1,4,8,16,32 --out /workspace/run/teacher/calibration    # G2
bash infra/bootstrap_teacher.sh serve <best slots>
draftkit teacher rollout --split eval,transfer --out /workspace/run/rollouts --slots <best>
draftkit teacher rollout --split train --tokens 2e6 --out /workspace/run/rollouts --slots <best>
```

`infra/pilot.sh teacher` runs these five in a row on the teacher, stopping if G2 fails, and `infra/pilot.sh trainer`
the three below on the trainer; its header has the commands that start them. `infra/release.sh $RUN <role>`, left
running here, then waits for a machine's pilot to end, pulls and verifies it, and destroys it alone.

Rent the trainer (`infra/vast.sh rent trainer $RUN`), push it the rollouts from the pulls
(`rsync runs/$RUN/teacher/rollouts/ root@<trainer>:/workspace/run/rollouts/`), and on it:

```sh
draftkit replay --draft Qwen/Qwen3.5-0.8B --revision <DRAFT_REV> --out /workspace/run/replay/stock
draftkit train configs/train.yaml --sweep pilot --out /workspace/run/train          # writes train/sweep.json
draftkit replay --draft /workspace/run/train/<best run>/best --out /workspace/run/replay/pilot
```

Level 3 needs the mesh as it is: a bridge with `-pass k -hidden fp4` and its server for each k (`BRIDGE_FLAGS`), and
one bridge whose only consumer is the stock 0.8B GGUF on a V100. From the trusted machine:

```sh
uv run draftkit meshtrace --server http://<server of the -pass 1 bridge> --out runs/$RUN/mesh   # then 2, 3, 4, 5, 8, 10
uv run draftkit meshtrace --draft-server http://<server of the draft's bridge> --out runs/$RUN/mesh
uv run draftkit project --replay runs/$RUN/trainer/replay --mesh runs/$RUN/mesh                 # G3 (b)
```

G3 reads `score.json` of `replay/stock` and `replay/pilot` (a), `mesh/project.json` (b), `train/sweep.json`'s
`gains_per_doubling` and `suggested_tokens` (c). Push the pulled `sweep.json` to the teacher's `/workspace/run/train/`.
The trainer's work is done: `infra/collect.sh pull $RUN`, `infra/collect.sh verify $RUN trainer` and
`infra/vast.sh destroy $RUN trainer` release it alone. The teacher stays, and on it:

```sh
draftkit teacher rollout --split train --tokens 20e6 --out /workspace/run/rollouts      # stage 4, to G3's size
bash infra/bootstrap_trainer.sh                                                          # stage 5 on its GPUs
draftkit train configs/train.yaml --config best --out /workspace/run/train/final   # reads /workspace/run/train/sweep.json
draftkit export --checkpoint /workspace/run/train/final/best --out /workspace/run/export \
  --target-gguf /workspace/models/target/Qwen3.8-Flash-Next-Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00004.gguf  # G4
draftkit replay --draft /workspace/run/train/final/best --out /workspace/run/replay/tuned
draftkit bench configs/bench.yaml --out /workspace/run/bench                             # stage 6, level 2
draftkit replay --draft Qwen/Qwen3.5-0.8B --revision <DRAFT_REV> --rollouts /workspace/run/bench/rollouts \
  --split bench --out /workspace/run/replay/bench-stock                                   # G1's prediction
draftkit replay --draft /workspace/run/train/final/best --rollouts /workspace/run/bench/rollouts \
  --split bench --out /workspace/run/replay/bench-tuned
```

**Stages 7 and 8**, on the trusted machine:

```sh
uv run draftkit project --replay runs/$RUN/teacher/replay --mesh runs/$RUN/mesh
uv run draftkit report runs/$RUN
infra/collect.sh pull $RUN       # each machine writes MANIFEST.sha256, then a last rsync
infra/collect.sh verify $RUN     # every checksum, then section 9's inventory row by row; writes runs/$RUN/VERIFIED
infra/vast.sh destroy $RUN       # refuses without VERIFIED; destroys only draft-$RUN-* instances
infra/vast.sh list               # what is left on the account
```

## Checked here, 2026-11-25

- **G0 passes.** The target's Q4_K_M at the pinned revision (its header, fetched with a range request) and the stock
  0.8B GGUF have the same 248,320 token ids, none differing. The mesh's `tokenizer.json` agrees with both.
- **The sampler port** returns the same uniform and token as `internal/sample.Pick` on 4,000 candidate sets printed by
  the Go package (ties, top-p cuts, negative seeds), and the same order as `TopK` on 500 tied sets.
- **Replay equals a live speculative loop** on a toy pair with the mesh's sampler: the same text as without a draft,
  and the same passes, exactly for G and A, within 3% on average over 300 seeds for B and C (γ of 2, 4, 8). With the
  formulas of B and C swapped, the counts miss by 20 to 35%.
- **The projection** reproduces the plan's orientation table (section 8.3). Its α = 0.9 row is 27.447 tokens/s,
  which the plan rounds to 27.5.
- **The loss** as printed: equal to a direct computation, zero when student and teacher agree, at or below the
  full-vocabulary values, finite gradients in bf16.
- **Rendering** gives the ids of transformers' `apply_chat_template` on the target's model dir, thinking and
  reasoning effort included. The template's `{% generation %}` tag needed a no-op extension.
- **llama-server** (this Mac's b12110, not the pinned b12675): `/completion` with `n_probs: 40` returns ids,
  log-probs and the final EOS as the recorder expects; greedy (temperature −1) still returns 40 log-probs; sampled
  tokens stay within the top 20; the recorded log-probs are raw (gap slope 1.0005 between temperature 0.5 and 1.0);
  every flag the plan names is in `--help`.
- **Replay on real text**: the bf16 0.8B over text the 0.8B Q4_K_M wrote gives τ(4) of 4.00 (G, greedy), 2.67 (A),
  3.04 (B) and 3.94 (C) at the mesh's default sampler: alignment is right and C's advantage shows.
- **Train and export**: a tiny random Qwen3.5 trains, checkpoints, selects by replay and resumes; the real 0.8B saved
  through `train.save` reloads to the same logits, converts with the pinned converter (`Qwen3_5ForCausalLM`,
  `--no-mtp`), quantises, and its token table equals the target's.
- **Level 2** against llama-server with the 0.8B as its own draft: 91% accepted, 0.56× the no-draft speed. That is
  the slowdown the plan expects on one machine for this model family.
- **meshtrace** on three local meshes of the 0.8B (splitmeshai's `run.sh`, `-pass 1, 2, 4`, and a one-consumer ring).

## Stage 1, the rehearsal: run rehearsal-1, 2026-11-26

One RTX A6000 (48 GB, Virginia) for 2.6 h: $1.52 plus about $0.10 of traffic. Qwen3.5-4B Q4_K_M was the target and the
stock 0.8B the draft; its report is [`reports/rehearsal-1/report.md`](reports/rehearsal-1/report.md). **G1 passes.**
Every row of the inventory came home and matched its checksum (127 files, 7.7 GB). The server's accepted share was
within 5 points of replay's prediction for the same requests in every draft configuration. Destroy left no instance
on the account.

| Step | Result |
|---|---|
| Manifest | 50,184 rollouts from all seven sources in 2 minutes, built on the host (this Mac could not download from Hugging Face that morning). gsm8k's train split has 7,473 rows, short of the 9,487 its share asks for. |
| Token tables | The 4B and the 0.8B: all 248,320 ids equal. |
| Calibration, G2 | 105 tokens/s at 1 slot, 230 at 32. Raw log-probs (slope 0.999), every flag present. Passes. |
| Rollouts | 1,500 (eval, transfer, train): 849,506 tokens at 221 to 253 tokens/s. 566 tokens a rollout on average (624 eval, 414 transfer, 661 train); the plan assumes 400. |
| Replay, stock 0.8B | τ(4) on eval: 3.07 (G, greedy), 2.71 (A), 2.84 (C). On transfer: 2.81, 2.51, 2.64. |
| Sweep | Three configurations of at most 10 steps: no gain at this size. On all eval rollouts the chosen checkpoint scores 2.866, the stock draft 2.893. |
| Export | Token table equal to the target's. Same top token as bf16: Q8_0 98.6%, Q4_K_M 90.0% (G4's bar fails again). |
| Level 2 | No draft: 145 tokens/s. The stock draft at 1 to 8 tokens: 34 to 43 tokens/s, with 71% down to 31% accepted. 53% at 3 tokens, against the 56% of the llama.cpp issue. |
| G1 | Server against replay: 0.4 to 2.0 points for stock at 1 to 8 tokens; 1.0 for tuned Q4_K_M; 3.2 for tuned Q8_0 (against the bf16 replay). |

It found and fixed:
- **The offer filter.** uv.lock's torch is built for CUDA 13.2, which needs a driver of 580 or later, and training
  runs in bf16, which needs Ampere or later. The old filter's cheapest offer was a Tesla P40. The new filter also
  requires 200 Mbit/s up for the trainer and rehearsal, excludes CMP mining cards and hosts in mainland China (no
  Hugging Face there), and has the server order offers by price. `MAX_DPH` keeps a price agreed beforehand. API calls
  have time limits, and host lookups are cached in `runs/<run>/hosts`.
- **The image** is now CUDA 13.0.3 devel under a date-stamped tag: it matches the driver floor and builds for
  Blackwell.
- **`rent`** ships the manifest with tar, since rsync arrives only with the bootstrap. `cd … && nohup … &` had held
  its ssh open for the whole bootstrap.
- **`serve`** died silently. With `pipefail`, the `ls` of two globs exits 2 when one matches nothing, so the
  bootstrap ended without a server. The teacher would have hit the same bug. The bootstrap now also installs rsync and
  tests bf16 on the GPU.
- **`prompts.load`** split lines at U+2028, which one manifest prompt contains. It now splits at "\n" only, with a
  test.
- **The patch above** stops llama-server from dropping the top 40 of a token that ends mid-character.
- **The `pkill` patterns** also matched shells whose commands named the server.
- **`export`** deletes its 1.6 GB copy of the checkpoint.
- **`bench`** pins `--spec-draft-p-min 0`, so each pass drafts exactly γ tokens, as replay assumes.
- **`destroy`** refused to read an unanswered API call as "nothing left".
- **The pulls** have ssh keep-alives.

Found, for the stages ahead:
- **The recorder is CPU-bound.** The 40 log-probs cost about 4 ms of one CPU core per token (a 2.2 GHz Broadwell
  here), and the GPU sat at 17%. A teacher with fast cores records faster; otherwise this caps the full run near
  230 tokens/s, about 24 h for 20M tokens.
- **Greedy texts with a draft are not bit-identical to those without.** At 2 or more drafted tokens, 24 to 30 of 40
  differ; at 1 token, none. llama.cpp's batched verification does not reproduce one-token decoding exactly for this
  model family.
- **Drafting on one GPU ran at a quarter of the no-draft speed** (0.25× to 0.27×) with llama.cpp. The plan expects a
  slowdown on one machine, though not this large; this Mac measured 0.56×.
- **The real run's manifest should be rendered with Flash-Next's template.** The rehearsal used the 4B's, whose
  `tokenizer.json` and `chat_template.jinja` differ; that only changes which prompts fall under the length limit.
- **This Mac's IPv4 failed for most of an hour while IPv6 worked**, and vast.ai's API and ssh proxies are IPv4 only.
  The pull went through in bursts. The full run pulls 20 to 30 GB.
- **`causal_conv1d` is not installed**, so transformers runs the DeltaNet convolution in slower PyTorch. Replay and
  the sweep were fast enough.
- **Level 3 in the rehearsal reused this Mac's 0.8B meshes from 2026-11-25** (see `runs/rehearsal-1/mesh/README.txt`).
  Its tokens/s are not the 4B's.

Not checked: any Flash-Next rollout or the teacher role on several GPUs, the vLLM backend, a sweep at the pilot's
size, and level 3 on the real mesh.

## Stages 2 and 3, the pilot: run flash-1, 2026-11-26 and 27

Four L40S for 8.2 h as the teacher, four V100s for an hour as the ring and one RTX PRO 4500 for 5.6 h as the trainer:
$19.06 of rented time, $20.37 with disk and traffic, 12.9 hours from the first rental to the last destroy. Its report
is [`reports/flash-1/report.md`](reports/flash-1/report.md). **G2 passes. Of G3, (a) fails and (b) passes.** Trained on
2.14M tokens, the draft yields 1.4% more tokens a pass than the stock 0.8B on eval and 0.4% more on transfer; the gate
wants 10% and 5%. On the ring's measured times the stock draft projects to 1.89× the no-draft speed and the tuned one
to 1.91×. Both machines' files came home and matched their checksums (35 and 87 files, 15 GB). Destroy left no
instance on the account.

| Step | Result |
|---|---|
| Manifest | 50,184 rollouts (eval 1,654, transfer 544, train 47,986), rendered with Flash-Next's template: the same lines as the rehearsal's, by sha256. |
| Teacher | 4 L40S (46 GB each), a Xeon Gold 6430, 1.5 TB of RAM, Japan, $1.94/h. Flash-Next Q4_K_M takes 92 GB of the GPUs with 32 slots; about 37 GB of the file stays in host memory. |
| Token tables, G0 | On the downloaded files: all 248,320 ids equal. |
| Calibration, G2 | 60, 76, 94, 107 and 135 tokens/s at 1, 4, 8, 16 and 32 slots. Raw log-probs (slope 1.000), every flag present. **G2 passes.** A server with 64 slots is slower: 116 tokens/s at 32 requests, 108 at 64 (`teacher/calibration-np64`). |
| Ring | Four stages of 12 layers through the public bridge with `-hidden fp4`: V100S in Poland, the UK and Germany, a V100 in Bulgaria as the head; $0.99/h for 62 minutes. Every measured hop went over a direct link. |
| T_ring(k) | 93.4, 98.5, 102.4, 109.0, 112.6, 119.3, 123.9, 128.9, 151.3 and 154.7 ms for 1 to 10 rows (51 to 519 passes each). The links are 66 to 69 ms of every pass; the rest is compute. |
| Decode step | 94.2 to 94.6 ms after a prompt in passes of 1 to 10 rows; 92.2 to 92.3 ms under the bridge's own flags (`mesh/as-found`). |
| Draft step | The stock 0.8B Q4_K_M as a second consumer on the head's V100: 4.38 ms a token. |
| A perfect draft | 3.5× the no-draft speed at 4 drafted tokens, 4.6× at 9: G3 (b) is within reach. 1.2× needs 1.34 tokens a pass at 1 drafted token, 1.73 at 4. |
| Smoke replay | The stock 0.8B over the first 200 eval rollouts, on this Mac: τ(4) of 3.00 (G, greedy) and 2.58 (A), so the recordings are aligned. On the ring's times that is 2.08× and 1.79× the no-draft speed. |
| Rollouts | 32 slots, 5 h 52 min: eval 1,654 rollouts (851,887 tokens), transfer 544 (158,460), train 4,000 (2,139,524). 149 tokens/s over the recording, 150 to 155 on full shards. No response was refused. Each split's raw check passes (slopes 0.993, 1.001 and 1.000). |
| Teacher, released | Its 35 files matched its manifest here; destroyed at 05:33 on the 27th after 8.2 h: $15.91. |
| Trainer | One RTX PRO 4500 Blackwell (32 GB), Belgium, $0.38/h. Its copy of the rollouts equals the teacher's manifest by sha256. Peak memory 16.0 GiB on the largest micro-batch 20 shuffles make (26,624 tokens), 11.1 GiB in a checkpoint's replay. |
| Replay, stock | The stock 0.8B over all 2,198 eval and transfer rollouts, 2.5 minutes: τ(4) of 2.717 on eval (G greedy 2.803, A 2.631) and 2.675 on transfer (2.752, 2.597). On the ring's times: 1.95× and 1.83× the no-draft speed at 4 drafted tokens. |
| Sweep | Nine configurations in 4 h 10 min, about 36 minutes for one of 180 steps. τ(4) of each one's best checkpoint on the 300 selection rollouts, where the stock draft scores 2.743: KL 2.754, TV 2.748, mix 2.758, mix with cross-entropy 2.756, all at 2e-5; mix at 1e-5 2.782, at 5e-5 2.695. Chosen: `mix-lr1e-05/ckpt-000120`. |
| Learning curve | Mix at 1e-5 on 0.28M, 0.55M, 1.07M and 2.14M tokens: 2.760, 2.767, 2.771 and 2.782. A doubling adds 0.26%, 0.15% and 0.39%. Every fraction has the same shares of sources and profiles. |
| Replay, pilot | The chosen checkpoint over the same 2,198 rollouts: τ(4) of 2.756 on eval (G greedy 2.847, A 2.665) and 2.687 on transfer (2.761, 2.612). |
| G3 (a) | Against stock: +1.42% on eval (95% interval 1.25 to 1.60, resampling rollouts, both drafts on the same ones) and +0.44% on transfer (0.07 to 0.81). On the 898 eval rollouts that selected no checkpoint: +1.40%. The gate wants +10% and +5%. **Fails.** |
| G3 (b) | 1.914× the no-draft speed at 4 drafted tokens: 20.9 tokens/s (G, greedy) and 19.6 (A) against 10.57. The gate wants 1.2×. **Passes**, as the stock draft does at 1.887×. Against the decode step as found (92.3 ms) both are 2.5% lower. Rollback is taken as free; 1.2× holds up to 80 ms of it a pass. |
| G3 (c) | No doubling adds 1.5%, so `suggested_tokens` is the pilot's own 2,139,524: by the plan's rule, more data is not worth recording. At the measured slope 20M tokens would add about 1%. |
| Trainer, released | Its 87 files (14 GB) matched its manifest here; destroyed at 10:15 on the 27th after 5.6 h: $2.13. |

It found and fixed:
- **The teacher's download hung.** That host's link stalls single connections: one gave 2.5 MB/s, 128 together
  72 MB/s, and `hf download` sat at 57 of 119 GB with all its connections stuck and no error. `infra/fetch.sh` now
  downloads the GGUFs in 32 MiB ranges over 128 connections, takes a stalled range again, resumes, and gives a file
  its name only when its sha256 is the repo's; the bootstrap uses it. vast.ai listed that machine at 622 Mbit/s down.
- **vast.ai's offer search answers with a sample**: 64 offers a call, a different 64 each time (338 distinct ones in
  ten calls). `rent`'s cheapest offer is the cheapest of one sample, and a machine seen a minute ago is missing from
  the next call. `MACHINE=<machine_id> infra/vast.sh rent ...` asks for one machine, which the search answers every
  time; the trainer was rented that way.
- **`draftkit project --out`** stopped when its directory did not exist; it makes it now.

Found, for the stages ahead:
- **More slots do not help the teacher.** Its four GPUs take turns (`-sm layer`), each 16 to 23% busy while it
  records, so its 135 to 155 tokens/s is one stream of layers: 20M tokens would take 37 hours on this machine,
  about $72.
- **The recorder looks at its budget between shards.** Asked for 2e6 train tokens it wrote 2.14M: one more shard of
  500 rollouts, half an hour.
- **A faster card does not train faster.** 3,100 positions/s on the RTX PRO 4500, as on the rehearsal's A6000, with
  the GPU 100% busy. transformers reports that `causal_conv1d` is not installed and runs its reference
  implementation. The first micro-batch of each batch size takes 3 to 27 s more, once a process. 24 GB is enough.
- **The learning rate decides, the loss does not, and the best rate is the lowest one tried.** The four losses at 2e-5
  end within 0.4% of each other. From the first half of the first epoch to the second, on text the model has not
  seen, the training loss falls 5% at 1e-5 and 2% at 2e-5 and rises 4% at 5e-5, which loses 4% of τ(4) in its first
  30 steps and ends 1.8% under stock. Nothing under 1e-5 was run.
- **Training memorises.** The training loss drops when an epoch brings the same text again (mix at 1e-5: 0.56, 0.44,
  0.37 by epoch) while the selection score stays within 0.5%. An eighth of the data gives 0.6% after 8 steps; all of
  it gives 1.4%.
- **The gain is in thinking texts and in rules B and C, which the primary score leaves out.** τ(4), tuned over stock:

  | | greedy, G | default, A | default, B | default, C | thinking, A | thinking, B | thinking, C |
  |---|---|---|---|---|---|---|---|
  | eval | +1.6% | +1.3% | +4.0% | +3.6% | +5.9% | +8.2% | +9.3% |
  | transfer | +0.3% | +0.6% | +3.5% | +3.2% | +6.9% | +9.3% | +10.3% |

  With the stock draft rule A leads C on the default profile (2.631 and 2.552 on eval); with the tuned one they are
  close (2.665 and 2.645), and on thinking texts C leads (2.631 against A's 2.588).
- **A pull removes every verification mark**, so the trainer's pull removed `VERIFIED.teacher`. The teacher's check is
  in `release-teacher.log`, and both manifests were checked again at the end.
- **The head's decode compute has two values.** 12.7 ms in most sessions, 6.1 ms in 3 of 17, for the same 12 layers
  and request; the decode step is then 86 to 89 ms. The projection uses the slower, usual one.
- **Pass time jumps between 8 and 9 rows** (129 to 151 ms), all of it compute.
- **The log-probs move under batching more than the 4B's did.** The eval split's raw check found one of 180 pairs
  1.16 apart between two calls with the same prompt (slope 0.993, so no temperature is applied).
- **The bridge now runs a build of splitmeshai's main** (ffdeba0): `deploy.sh` builds what is checked out, and the
  binary of 21 November came from 2d4549c with uncommitted changes. Git shows no Go change between them. The old
  binary is in `runs/flash-1/`. The unit's flags are as they were. The four consumers' keys stay in its
  `authorized_keys`; their machines are destroyed.

## Where this differs from the plan, and what it found

- **G4's quantisation bar.** The plan wants Q4_K_M within 1 point of bf16 on the top token, else Q8_0. On the stock
  0.8B (1,800 tokens of eval text) Q4_K_M agreed 91.4% of the time and Q8_0 98.6%: as written, both fail. Set the bar
  before the run.
- **The head's output layer.** A prompt pass skips the head's output layer and draw; a verification pass needs them
  for every row. On a local mesh that was 2.9 ms a row of the 0.8B. `project` adds the decode step less the
  `-pass 1` prompt pass for each row, so T_ring(1) is today's decode step.
- **Converter and binaries must share a tag.** A GGUF from the b12675 converter writes merged DeltaNet tensors that
  b12110 cannot load. `export` warns when its binaries do not come from the converter's checkout.
- **The raw-log-prob check** compares the slope of log-prob gaps between two temperatures, not single values:
  batching moved single values by up to 0.09.
- **llama-server is patched** (`infra/llama-server-probs.patch`, one line; the bootstrap applies it and records
  `manifest/llama-cpp.diff`). The server holds back a token that ends mid-character until the character is complete,
  and drops that token's probabilities with it. In the rehearsal, 1 request in 12 lost the top 40 at two positions
  and the recorder refused it. With the patch, every written token has its top 40.
- **meshtrace** takes one `--server` per bridge, each started with its own `-pass k`, since a bridge's pass size is
  set when it starts.
- **Training resumes by configuration**, not mid-run: a finished configuration is skipped, an unfinished one starts
  over. Mid-run resume needs the optimizer state in the checkpoints (4 GB each).
- **The report has tables, no charts.** τ(γ) per arm, acceptance by position, sources, profiles, the learning curve,
  the quantisation check, level 2 against replay's prediction, the projection, and the cost.
- **The sweep keeps one checkpoint a configuration**, its best by replay; the final run keeps all of its own. Kept
  whole, a sweep is about 130 checkpoints of 3 GB: more than the trainer's 120 GB disk, and than any pull.
- **One machine can go before the run ends.** `infra/collect.sh verify $RUN <role>` checks that instance's manifest
  and checksums without the run's inventory, and `infra/vast.sh destroy $RUN <role>` then removes it alone.

Decisions left to you: the go or no-go after G3, and those of section 11: where the draft lives in public, your own
prompts, the full size, the acceptance rule the mesh builds, and the vLLM fast path.

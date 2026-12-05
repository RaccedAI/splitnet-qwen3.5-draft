"""draftkit: every step of the plan, each resumable. On a rented machine the run directory is $DRAFT_RUN
(default /workspace/run): the one directory that gets pulled."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

RUN = Path(os.environ.get("DRAFT_RUN", "/workspace/run"))
MODEL_DIR = os.environ.get("DRAFT_MODEL_DIR", "/workspace/models/target-dir")  # the mesh's model dir of the target


def main(argv=None):
    ap = argparse.ArgumentParser(prog="draftkit", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prompts", help="build the prompt manifest")
    p.add_argument("action", choices=["build"])
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--model-dir", default=MODEL_DIR, help="the target's tokenizer and chat template")

    p = sub.add_parser("vocab-check", help="token tables id for id (G0); a directory is read as tokenizer.json")
    p.add_argument("a")
    p.add_argument("b")

    p = sub.add_parser("teacher", help="rollouts with top-K log-probs, or the calibration of stage 2")
    p.add_argument("action", choices=["rollout", "calibrate"])
    p.add_argument("--run-config", default="configs/run.pilot.yaml")
    p.add_argument("--manifest", default=str(RUN / "manifest/prompts.jsonl"))
    p.add_argument("--model-dir", default=MODEL_DIR)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="train", help="comma-separated: eval,transfer or train")
    p.add_argument("--tokens", type=float, help="stop a split once this many tokens are written on this machine")
    p.add_argument("--slots", help="requests in flight; calibrate: a list such as 1,4,8,16,32")
    p.add_argument("--server")
    p.add_argument("--backend", choices=["llamacpp", "vllm"])
    p.add_argument("--machine", default="0/1", help="i/N: write the shards whose index mod N is i")
    p.add_argument("--until", type=float, help="epoch seconds: start no shard that would end after it")

    p = sub.add_parser("replay", help="level 1: tokens per pass of a draft on recorded rollouts")
    p.add_argument("--draft", required=True, help="a Hugging Face repo id, a checkpoint directory, or a .gguf file "
                   "(run by the llama.cpp of $LLAMA_CPP)")
    p.add_argument("--revision")
    p.add_argument("--rollouts", default=str(RUN / "rollouts"))
    p.add_argument("--split", default="eval,transfer")
    p.add_argument("--profiles", default="configs/prompts.yaml")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", required=True)

    p = sub.add_parser("train", help="the fine-tune: the pilot's sweep, one configuration, or arms of the config")
    p.add_argument("config")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sweep", choices=["pilot"])
    g.add_argument("--config", dest="config_name", help="best (from the sweep) or a loss of train.yaml")
    g.add_argument("--arms", help="comma-separated arms of the config, one after another, each into <out>/<arm>")
    p.add_argument("--rollouts", default=str(RUN / "rollouts"))
    p.add_argument("--eval-old", help="an earlier run's rollouts: its eval split is the old set of every checkpoint")
    p.add_argument("--profiles", default="configs/prompts.yaml")
    p.add_argument("--sweep-file")
    p.add_argument("--out", required=True)

    p = sub.add_parser("export", help="a checkpoint to GGUF bf16, Q8_0 and Q4_K_M, with the checks of G4")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--llama-cpp", default="/workspace/llama.cpp")
    p.add_argument("--model-dir", default=MODEL_DIR)
    p.add_argument("--target-gguf", help="the target's first shard, for the token table check")
    p.add_argument("--rollouts", default=str(RUN / "rollouts"), help="eval text for the quantisation check")
    p.add_argument("--kl-tokens", type=int, default=10000)
    p.add_argument("--calib", help="train rollouts: the Q4_K_M file gets an importance matrix of their text and the "
                   "mix of precisions of the file the mesh loads today (infra/q4-mesh.types; needs llama-imatrix)")

    p = sub.add_parser("bench", help="level 2: llama-server with and without each draft")
    p.add_argument("config")
    p.add_argument("--arms", help="comma-separated configurations to run (none, stock-n4, ...): all of them if not given")
    p.add_argument("--out", required=True)

    p = sub.add_parser("meshtrace", help="level 3's measurements: T_ring(k) and the draft step, from trace chunks")
    p.add_argument("--server", action="append", default=[], help="a mesh server whose bridge runs -pass k (repeat)")
    p.add_argument("--draft-server", help="a mesh server whose only consumer is the draft")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--out", required=True)

    p = sub.add_parser("project", help="level 3: replayed tokens per pass and measured pass times to tokens/s")
    p.add_argument("--replay", required=True, help="a directory of replays, one subdirectory per arm")
    p.add_argument("--mesh", required=True)
    p.add_argument("--rollback-ms", type=float, default=0.0)
    p.add_argument("--out")

    p = sub.add_parser("report", help="reports/<run>/report.md from the raw files of a run")
    p.add_argument("run_dir")
    p.add_argument("--out")

    a = ap.parse_args(argv)
    if a.cmd == "prompts":
        from . import prompts
        prompts.build(a.config, a.out, a.model_dir)
    elif a.cmd == "vocab-check":
        from . import vocab
        r = vocab.compare(a.a, a.b)
        print(json.dumps(r, indent=1, ensure_ascii=False))
        sys.exit(0 if r["equal"] else 1)
    elif a.cmd == "teacher":
        import yaml
        from . import teacher
        rc = yaml.safe_load(Path(a.run_config).read_text())
        server, backend = a.server or rc["server"], a.backend or rc["backend"]
        if a.action == "calibrate":
            slots = [int(x) for x in (a.slots or "1,4,8,16,32").split(",")]
            r = asyncio.run(teacher.calibrate(a.manifest, a.out, server, a.model_dir, slots, rc["k"], 256, backend))
            sys.exit(0 if r["g2"] else 1)
        i, n = (int(x) for x in a.machine.split("/"))
        asyncio.run(teacher.rollout(a.manifest, a.split.split(","), a.out, server, a.model_dir, a.tokens,
                                    int(a.slots or rc["slots"]), rc["k"], rc["n_predict"], rc["shard_size"], (i, n),
                                    backend, a.until))
    elif a.cmd == "replay":
        from . import replay
        replay.run(a.draft, a.rollouts, a.out, a.split.split(","), a.profiles, a.limit, a.revision)
    elif a.cmd == "train":
        from . import train
        train.main(a.config, a.out, a.rollouts, a.sweep, a.config_name, a.profiles, a.sweep_file,
                   a.arms and a.arms.split(","), a.eval_old)
    elif a.cmd == "export":
        from . import export
        export.export(a.checkpoint, a.out, a.llama_cpp, a.model_dir, a.target_gguf,
                      a.rollouts if Path(a.rollouts, "eval").exists() else None, a.kl_tokens, a.calib)
    elif a.cmd == "bench":
        from . import bench
        bench.main(a.config, a.out, a.arms and a.arms.split(","))
    elif a.cmd == "meshtrace":
        from . import meshtrace
        meshtrace.measure(a.server, a.draft_server, a.out, a.max_tokens)
    elif a.cmd == "project":
        from . import project
        project.project(a.replay, a.mesh, a.rollback_ms, out=a.out)
    elif a.cmd == "report":
        from . import report
        report.main(a.run_dir, a.out)


if __name__ == "__main__":
    main()

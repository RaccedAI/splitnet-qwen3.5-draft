"""The store documents of the page "Flash-3 Pilot Outcome" (a Dashboard-type artifact), as JSON files under store/:
    uv run python reports/flash-3/page/build.py
files-index.json holds index.html as the document files/index.html; batch.json lists every write (dash/meta, a
dataset document for each uploaded data file named in assets.json, the page) for one ArtifactData batch. The data
files themselves (data/*.json, written by ../analysis.py) are uploaded to the artifact as assets first; assets.json
maps each dataset to the id its upload was given. A document that already exists is written only with the version it
was last read at: store/versions.json maps "<collection>/<doc_id>" to that version (leave the file out for a new
dashboard)."""
import datetime
import json
from pathlib import Path

P = Path(__file__).parent
SETS = {
    "arms": ("Arms against the stock draft", "Each arm's last step and averaged weights against the stock draft, on every held-out set."),
    "pairs": ("One draft against another", "Two drafts on the same rollouts: breadth, depth, the loss, the rate, thinking text, the stock 2B."),
    "kinds": ("Gain by kind of text", "Gains over the stock draft by kind of text, on the new test set and the checking half of the new eval."),
    "curve": ("Learning curve", "Arm 1's averaged weights at each checkpoint of its pass, and flash-2's four sizes of data."),
    "paths": ("Checkpoints on selection rollouts", "Each arm's score at eleven checkpoints, on the rollouts training reads."),
    "files": ("Draft files against today's file", "Each file of the stock draft, flash-2's checkpoint and the final draft against the file the mesh loads today."),
    "final": ("The final draft", "The chosen arm's averaged weights on every held-out set, and its files against today's file."),
    "questions": ("The plan's questions", "What each question of the plan asked and what the run measured."),
    "ring": ("Speed projected on the ring", "Tokens per pass with flash-1's measured ring times: speed against no draft."),
    "machines": ("Rented machines", "Hours and cost of each rented machine, and the total by the account's credit."),
    "recording": ("What was recorded", "Rollouts and tokens the target wrote, by kind of text and sampler profile."),
}
blobs = json.loads((P / "assets.json").read_text())
at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
(P / "store").mkdir(exist_ok=True)
(P / "store/files-index.json").write_text(json.dumps({"text": (P / "index.html").read_text()}))
writes = [{"op": "set", "collection": "dash", "doc_id": "meta", "data": {"title": "Flash-3 Pilot Outcome", "lang": "en"}}]
for name, (title, description) in SETS.items():
    writes.append({"op": "set", "collection": "datasets", "doc_id": name, "data": {
        "title": title, "description": description,
        "source": {"kind": "file", "url": f"/_blob/{blobs[name]}", "name": f"{name}.json", "format": "json"},
        "updated": {"at": at, "by": "Claude"}, "fixed": True}})
writes.append({"op": "set", "collection": "files", "doc_id": "index.html", "file_path": str((P / "store/files-index.json").resolve())})
seen = json.loads(v.read_text()) if (v := P / "store/versions.json").exists() else {}
for w in writes:
    if f"{w['collection']}/{w['doc_id']}" in seen:
        w["if_version"] = seen[f"{w['collection']}/{w['doc_id']}"]
(P / "store/batch.json").write_text(json.dumps(writes, indent=1) + "\n")
print(len(writes), "writes;", "index.html", len((P / "index.html").read_text()), "characters")

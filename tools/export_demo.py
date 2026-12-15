"""Publish only synthetic source text and the measured pilot responses."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "data/generated"
run = root / "artifacts/results/20261119T153923Z"
records = {}
for split in ("test_iid", "test_ood"):
    with (source / f"{split}.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            records[row["example_id"]] = row["input_text"]
cases = {}
with (run / "predictions.jsonl").open(encoding="utf8") as stream:
    for line in stream:
        row = json.loads(line)
        key = row["example_id"]
        case = cases.setdefault(key, dict(source=records[key], layout=row["layout_id"],
                                          expected=row["expected"]))
        case[row["scenario"]] = {k: row[k] for k in (
            "raw_output", "invoice_exact_match", "schema_valid", "latency_ms")}
payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
(root / "docs/pilot.js").write_text("const cases = " + payload + ";\n", encoding="utf8")

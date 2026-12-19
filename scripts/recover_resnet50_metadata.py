import argparse
import json
import time
from pathlib import Path

FIELDS = ("epochs", "batch_size", "optimizer", "lr", "weight_decay", "loss", "scheduler", "best_epoch")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--out", default="outputs/regression_audit/resnet50_metadata_recovery.json")
    args = parser.parse_args()

    t0 = time.monotonic()
    root = Path(args.root)
    ledger = []

    for arch in ("densenet121", "resnet50"):
        for seed in (42, 100, 2026):
            meta_path = root / "outputs/localhost_bundle/requirement2" / arch / f"seed_{seed}/run_metadata.json"
            record = {
                "arch": arch,
                "seed": seed,
                "requirement2_metadata_exists": meta_path.is_file(),
                "recovered_fields": {k: None for k in FIELDS},
                "extra_candidate_files": [],
                "status": "missing_local_metadata",
            }
            if meta_path.is_file():
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                record["recovered_fields"] = {k: data.get(k) for k in FIELDS}
                record["status"] = "partial_or_complete"

            for p in root.rglob("*"):
                if time.monotonic() - t0 > args.max_seconds:
                    record["status"] = "timed_out_30m_cap"
                    break
                if not p.is_file() or ".venv" in p.parts:
                    continue
                low = str(p).lower()
                if arch in low and f"seed_{seed}" in low and p.suffix.lower() in {".json", ".yaml", ".yml", ".log", ".txt"}:
                    if p != meta_path:
                        record["extra_candidate_files"].append(str(p.relative_to(root)))
                        if len(record["extra_candidate_files"]) >= 15:
                            break
            ledger.append(record)

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"elapsed_seconds": round(time.monotonic() - t0, 2), "records": ledger}, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {time.monotonic() - t0:.2f}s")

if __name__ == "__main__":
    main()

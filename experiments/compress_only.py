"""PC A — Compressione: produce container .gapcomp autosufficienti."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compression.codecs import ALGORITHMS
from compression.container import pack_container
from compression.residuals import encode_residuals

BASE = Path(".")
PHASE2_DIR = BASE / "experiments/outputs/phase2"
PHASE5_DIR = BASE / "experiments/outputs/phase5"
CONTAINERS_DIR = BASE / "experiments/outputs/containers"
DEV_DIR = BASE / "data/dev"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compress_all(model_id: str, doc_id: str, algorithms: list[str]) -> list[dict]:
    orig_path = DEV_DIR / f"{doc_id}.txt"
    if orig_path.exists():
        original_bytes = orig_path.read_bytes()
        original_sha = sha256_bytes(original_bytes)
        orig_len = len(original_bytes)
    else:
        print(f"  WARN: originale non trovato in {orig_path}, procedo senza hash/bytes originali")
        original_sha = ""
        orig_len = 0

    in_phase2 = PHASE2_DIR / doc_id
    in_phase5 = PHASE5_DIR / model_id / doc_id
    out_dir = CONTAINERS_DIR / model_id / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    p5_files = sorted(in_phase5.glob("*.json"))
    if not p5_files:
        raise FileNotFoundError(f"Nessuna predizione in {in_phase5}")

    rows: list[dict] = []
    print(f"\n=== COMPRESSIONE su PC A — {model_id} / {doc_id} ({len(p5_files)} combinazioni) ===")

    for i, p5_path in enumerate(p5_files, start=1):
        tag = p5_path.stem
        p5 = json.loads(p5_path.read_text(encoding="utf-8"))
        if "error" in p5:
            print(f"  [{i:02d}/{len(p5_files)}] SKIP {tag} (contiene errore di Fase 5)", flush=True)
            continue

        strategy = p5["strategy"]
        ratio = p5["ratio"]
        condition = p5["condition"]
        model_corrections = p5["corrections"]

        skeleton_bytes = (in_phase2 / f"{tag}_skeleton.txt").read_bytes()
        manifest_bytes = (in_phase2 / f"{tag}_manifest.jsonl").read_bytes()
        oracle = load_jsonl(in_phase2 / f"{tag}_oracle.jsonl")
        manifest = load_jsonl(in_phase2 / f"{tag}_manifest.jsonl")

        residuals_bytes, res_stats = encode_residuals(manifest, model_corrections, oracle)
        model_corrections_bytes = json.dumps(
            model_corrections, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

        for algo in algorithms:
            blob, header = pack_container(
                doc_id=doc_id,
                strategy=strategy,
                ratio=ratio,
                condition=condition,
                model_id=model_id,
                algorithm=algo,
                original_sha256=original_sha,
                skeleton_bytes=skeleton_bytes,
                manifest_bytes=manifest_bytes,
                residuals_bytes=residuals_bytes,
                model_corrections_bytes=model_corrections_bytes,
            )
            out_path = out_dir / f"{tag}.{algo}.gapcomp"
            out_path.write_bytes(blob)

            streams = header["streams"]
            combined = sum(streams[s]["comp_len"] for s in streams)
            row = {
                "model_id": model_id,
                "doc_id": doc_id,
                "tag": tag,
                "strategy": strategy,
                "ratio_target": ratio,
                "condition": condition,
                "algorithm": algo,
                "orig_bytes": orig_len,
                "container_bytes": len(blob),
                "skel_comp": streams["skeleton"]["comp_len"],
                "manifest_comp": streams["manifest_or_placeholder"]["comp_len"],
                "residuals_comp": streams["residuals"]["comp_len"],
                "corrections_comp": streams["model_corrections"]["comp_len"],
                "combined_comp": combined,
                "ratio_combined": round(combined / orig_len, 6) if orig_len else None,
                "ratio_container": round(len(blob) / orig_len, 6) if orig_len else None,
                "n_exact_hits": res_stats["n_exact_hits"],
                "exact_hit_rate": res_stats["exact_hit_rate"],
                "original_sha256": original_sha,
            }
            rows.append(row)

        print(f"  [{i:02d}/{len(p5_files)}] {tag}  -> {len(algorithms)} container", flush=True)

    if not rows:
        raise RuntimeError("Nessun container generato (controlla gli output di Fase 5).")

    csv_path = out_dir / "compression_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nReport: {csv_path}")
    print(f"Container in: {out_dir}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="PC A: comprime e produce container autosufficienti")
    parser.add_argument("--model", required=True, help="model_1, model_2, ...")
    parser.add_argument("--doc-id", default="finewiki_it_small_001")
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=list(ALGORITHMS))
    args = parser.parse_args()

    compress_all(args.model, args.doc_id, args.algorithms)


if __name__ == "__main__":
    main()

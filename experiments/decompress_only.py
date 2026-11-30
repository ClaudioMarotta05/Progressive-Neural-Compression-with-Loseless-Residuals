"""PC B — Decompressione autonoma da container .gapcomp.

NON richiede:
  - l'oracle
  - il testo originale
  - file di predizioni esterni
  - il modello (le predizioni sono già nel container)

Verifica la ricostruzione confrontando l'hash del testo ricostruito
con original_sha256 scritto nell'header dal PC A.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compression.codecs import ALGORITHMS, compress_bytes
from compression.container import unpack_container
from compression.residuals import decode_residuals, reconstruct_text

BASE = Path(".")
CONTAINERS_DIR = BASE / "experiments/outputs/containers"
RECON_DIR = BASE / "experiments/outputs/reconstructions"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def baseline_ratio(original_sha256: str, reconstructed_bytes: bytes, algorithm: str) -> dict:
    """La baseline diretta si calcola sul testo ricostruito (equivalente all'originale se lossless)."""
    comp = compress_bytes(reconstructed_bytes, algorithm)
    return {
        "baseline_comp_bytes": len(comp),
        "baseline_ratio": len(comp) / len(reconstructed_bytes) if reconstructed_bytes else 0.0,
    }


def decompress_one(container_path: Path, write_text: bool = False) -> dict:
    blob = container_path.read_bytes()
    header, streams, checks = unpack_container(blob)
    algorithm = header["algorithm"]

    if not all(checks.values()):
        raise ValueError(f"Integrità stream fallita per {container_path}")

    strategy = header["strategy"]
    skeleton_text = streams["skeleton"].decode("utf-8")
    manifest = [
        json.loads(line)
        for line in streams["manifest_or_placeholder"].decode("utf-8").splitlines()
        if line.strip()
    ]
    model_corrections = json.loads(streams["model_corrections"].decode("utf-8"))

    gap_texts = decode_residuals(streams["residuals"], manifest, model_corrections)
    reconstructed = reconstruct_text(strategy, skeleton_text, manifest, gap_texts)
    reconstructed_bytes = reconstructed.encode("utf-8")
    reconstructed_sha = sha256_bytes(reconstructed_bytes)
    identity_lossless = reconstructed_sha == header["original_sha256"]

    comp_per_stream = {s: header["streams"][s]["comp_len"] for s in header["streams"]}
    raw_per_stream = {s: header["streams"][s]["raw_len"] for s in header["streams"]}
    combined_comp = sum(comp_per_stream.values())
    ratio_combined = combined_comp / len(reconstructed_bytes) if reconstructed_bytes else 0.0

    base = baseline_ratio(header["original_sha256"], reconstructed_bytes, algorithm)

    if write_text:
        out_dir = RECON_DIR / header["model_id"] / header["doc_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{container_path.stem}.txt").write_text(reconstructed, encoding="utf-8")

    return {
        "model_id": header["model_id"],
        "doc_id": header["doc_id"],
        "tag": container_path.stem.rsplit(".", 2)[0],
        "strategy": strategy,
        "ratio_target": header["ratio_target"],
        "condition": header["word_selection_condition"],
        "algorithm": algorithm,
        "container_bytes": len(blob),
        "reconstructed_bytes": len(reconstructed_bytes),
        "reconstructed_sha256": reconstructed_sha,
        "original_sha256": header["original_sha256"],
        "identity_lossless": identity_lossless,
        "streams_lossless": all(checks.values()),
        "skel_comp": comp_per_stream["skeleton"],
        "manifest_comp": comp_per_stream["manifest_or_placeholder"],
        "residuals_comp": comp_per_stream["residuals"],
        "corrections_comp": comp_per_stream["model_corrections"],
        "combined_comp": combined_comp,
        "ratio_combined": round(ratio_combined, 6),
        "ratio_container": round(len(blob) / len(reconstructed_bytes), 6) if reconstructed_bytes else 0.0,
        "baseline_comp": base["baseline_comp_bytes"],
        "baseline_ratio": round(base["baseline_ratio"], 6),
        "vs_baseline": round(combined_comp / base["baseline_comp_bytes"], 6) if base["baseline_comp_bytes"] else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="PC B: decomprime e verifica container .gapcomp")
    parser.add_argument("--model", required=True)
    parser.add_argument("--doc-id", default="finewiki_it_small_001")
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=list(ALGORITHMS))
    parser.add_argument("--write-text", action="store_true", help="Salva il testo ricostruito")
    args = parser.parse_args()

    in_dir = CONTAINERS_DIR / args.model / args.doc_id
    if not in_dir.exists():
        raise FileNotFoundError(f"Nessun container in {in_dir}")

    files = sorted(in_dir.glob("*.gapcomp"))
    print(f"\n=== DECOMPRESSIONE su PC B — {args.model} / {args.doc_id} ({len(files)} container) ===")

    rows: list[dict] = []
    failures = 0
    for i, cpath in enumerate(files, start=1):
        try:
            row = decompress_one(cpath, write_text=args.write_text)
        except Exception as e:
            print(f"  [{i:02d}/{len(files)}] FAIL {cpath.name}: {e}")
            failures += 1
            continue
        rows.append(row)
        if not row["identity_lossless"]:
            failures += 1
            print(f"  [{i:02d}/{len(files)}] {cpath.name} -> NON LOSSLESS")
        else:
            print(f"  [{i:02d}/{len(files)}] {cpath.name} -> OK", flush=True)

    if rows:
        out_dir = RECON_DIR / args.model / args.doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "decompression_report.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nReport: {csv_path}")

    print(f"\nTotale: {len(rows)} OK, {failures} FAIL su {len(files)}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

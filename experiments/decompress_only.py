"""PC B — Decompressione autonoma da archivi .zip (scheletro + residui compressi).

Ricostruisce le coordinate dei gap dai segnaposto [N] nello scheletro,
rigenera le predizioni tramite Ollama (con cache per combinazione) per
risolvere i residui '=', applica i residui '+testo' e salva i testi ricostruiti.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compression.codecs import ALGORITHMS, compress_bytes, decompress_bytes
from compression.residuals import decode_residuals, reconstruct_text
from elision.tokenizer import tokenize_with_placeholders
from inference.corrections import compute_corrections
from inference.prompts import build_prompt
from inference.runner import generate_chunked_ollama, load_config, set_determinism

BASE = Path(".")
CONTAINERS_DIR = BASE / "experiments/outputs/containers"
RECON_DIR = BASE / "experiments/outputs/reconstructions"
RAW_DIR = BASE / "data/raw"
DEV_DIR = BASE / "data/dev"

_PLACEHOLDER_RE = re.compile(r"^\[(\d+)\]$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


PHASE2_DIR = BASE / "experiments/outputs/phase2"

def load_or_build_manifest(doc_id: str, tag: str, strategy: str, skeleton_text: str) -> list[dict]:
    man_path = PHASE2_DIR / doc_id / f"{tag}_manifest.jsonl"
    if man_path.exists():
        return [json.loads(l) for l in man_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return build_manifest_from_skeleton(strategy, skeleton_text)

def build_manifest_from_skeleton(strategy: str, skeleton_text: str) -> list[dict]:
    """Ricostruisce le posizioni dei gap direttamente dai segnaposto [N] (Strategia B)."""
    if strategy != "B":
        raise ValueError(f"Strategia {strategy!r} non ricostruibile senza manifest nello zip.")
    skel_tokens = tokenize_with_placeholders(skeleton_text)
    manifest: list[dict] = []
    gap_id = 0
    for idx, tok in enumerate(skel_tokens):
        m = _PLACEHOLDER_RE.match(tok.text)
        if m:
            manifest.append({
                "gap_id": gap_id,
                "skeleton_pos": idx,
                "n_removed": int(m.group(1)),
                "orig_token_start": idx,
            })
            gap_id += 1
    return manifest


def get_or_compute_corrections(
    cache_dir: Path,
    tag: str,
    strategy: str,
    ratio: float,
    skeleton_text: str,
    manifest: list[dict],
    ollama_model: str,
    chunk_words: int,
    num_ctx: int,
    seed: int,
) -> list[dict]:
    """Esegue Ollama una sola volta per combinazione e salva in cache per gli altri codec."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{tag}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    print(f"    [Ollama {ollama_model}] Inferenza su {tag}...", flush=True)
    output = generate_chunked_ollama(
        model=ollama_model,
        strategy=strategy,
        skeleton=skeleton_text,
        build_prompt_fn=build_prompt,
        ratio=ratio,
        max_words_per_chunk=chunk_words,
        num_ctx=num_ctx,
        seed=seed,
        verbose=True,
    )
    corrections = compute_corrections(strategy, skeleton_text, output, manifest)
    cache_file.write_text(json.dumps(corrections, ensure_ascii=False), encoding="utf-8")
    return corrections


def find_reference_sha256(doc_id: str, meta_sha: str) -> str:
    if meta_sha:
        return meta_sha
    for folder in (RAW_DIR, DEV_DIR):
        p = folder / f"{doc_id}.txt"
        if p.exists():
            return sha256_bytes(p.read_bytes())
    return ""


def decompress_one(
    zip_path: Path,
    ollama_model: str,
    chunk_words: int,
    num_ctx: int,
    seed: int,
    write_text: bool = False,
) -> dict:
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        meta = json.loads(zf.read("meta.json").decode("utf-8"))
        algo = meta["algorithm"]
        skel_comp = zf.read(f"skeleton.{algo}")
        res_comp = zf.read(f"residuals.{algo}")

    skeleton_bytes = decompress_bytes(skel_comp, algo)
    residuals_bytes = decompress_bytes(res_comp, algo)

    if len(skeleton_bytes) != meta["skeleton_raw_len"]:
        raise ValueError(f"Lunghezza scheletro errata in {zip_path.name}")
    if len(residuals_bytes) != meta["residuals_raw_len"]:
        raise ValueError(f"Lunghezza residui errata in {zip_path.name}")

    strategy = meta["strategy"]
    model_id = meta["model_id"]
    doc_id = meta["doc_id"]
    tag = meta["tag"]

    skeleton_text = skeleton_bytes.decode("utf-8")
    manifest = load_or_build_manifest(doc_id, tag, strategy, skeleton_text)

    res_lines = residuals_bytes.decode("utf-8").split("\n") if residuals_bytes else []
    n_eq = sum(1 for l in res_lines if l == "=")

    cache_dir = RECON_DIR / model_id / doc_id / "_pred_cache"
    if n_eq > 0:
        model_corrections = get_or_compute_corrections(
            cache_dir=cache_dir,
            tag=tag,
            strategy=strategy,
            ratio=float(meta["ratio_target"]),
            skeleton_text=skeleton_text,
            manifest=manifest,
            ollama_model=ollama_model,
            chunk_words=chunk_words,
            num_ctx=num_ctx,
            seed=seed,
        )
    else:
        model_corrections = []

    gap_texts = decode_residuals(residuals_bytes, manifest, model_corrections)
    reconstructed = reconstruct_text(strategy, skeleton_text, manifest, gap_texts)
    reconstructed_bytes = reconstructed.encode("utf-8")
    reconstructed_sha = sha256_bytes(reconstructed_bytes)

    expected_sha = find_reference_sha256(doc_id, meta.get("original_sha256", ""))
    if expected_sha:
        identity_lossless: bool | str = reconstructed_sha == expected_sha
    else:
        identity_lossless = "N/A"

    combined_comp = len(skel_comp) + len(res_comp)
    base_comp = compress_bytes(reconstructed_bytes, algo)

    if write_text:
        out_dir = RECON_DIR / model_id / doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{tag}.{algo}.txt").write_text(reconstructed, encoding="utf-8")

    return {
        "model_id": model_id,
        "doc_id": doc_id,
        "tag": tag,
        "strategy": strategy,
        "ratio_target": meta["ratio_target"],
        "condition": meta["condition"],
        "algorithm": algo,
        "zip_bytes": zip_path.stat().st_size,
        "reconstructed_bytes": len(reconstructed_bytes),
        "reconstructed_sha256": reconstructed_sha,
        "original_sha256": expected_sha,
        "identity_lossless": identity_lossless,
        "n_gaps": len(manifest),
        "n_model_hits_eq": n_eq,
        "skel_comp": len(skel_comp),
        "residuals_comp": len(res_comp),
        "combined_comp": combined_comp,
        "ratio_combined": round(combined_comp / len(reconstructed_bytes), 6) if reconstructed_bytes else 0.0,
        "baseline_comp": len(base_comp),
        "baseline_ratio": round(len(base_comp) / len(reconstructed_bytes), 6) if reconstructed_bytes else 0.0,
        "vs_baseline": round(combined_comp / len(base_comp), 6) if base_comp else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="PC B: decomprime e verifica archivi .zip")
    parser.add_argument("--model", required=True)
    parser.add_argument("--doc-id", default="finewiki_it_small_001")
    parser.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=list(ALGORITHMS))
    parser.add_argument("--chunk-words", type=int, default=80)
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--write-text", action="store_true", help="Salva il testo ricostruito")
    args = parser.parse_args()

    cfg = load_config(BASE / "config/inference.yaml")
    model_entries = [m for m in cfg.get("models", []) if m["id"] == args.model]
    if not model_entries:
        raise ValueError(f"Modello {args.model!r} non trovato in config/inference.yaml")
    ollama_model = model_entries[0].get("ollama_model") or model_entries[0].get("hf_id")

    decoding = cfg.get("decoding", {})
    seed = int(decoding.get("seed", 42))
    num_ctx = args.num_ctx if args.num_ctx is not None else int(decoding.get("num_ctx", 2048))
    set_determinism(seed)

    in_dir = CONTAINERS_DIR / args.model / args.doc_id
    if not in_dir.exists():
        raise FileNotFoundError(f"Nessuna cartella in {in_dir}")

    allowed_algos = set(args.algorithms)
    files = [
        p for p in sorted(in_dir.glob("*.zip"))
        if len(p.stem.rsplit(".", 1)) == 2 and p.stem.rsplit(".", 1)[1] in allowed_algos
    ]
    print(f"\n=== DECOMPRESSIONE ZIP — {args.model} ({ollama_model}) / {args.doc_id} ({len(files)} archivi) ===")

    rows: list[dict] = []
    failures = 0
    for i, zpath in enumerate(files, start=1):
        try:
            row = decompress_one(
                zpath,
                ollama_model=ollama_model,
                chunk_words=args.chunk_words,
                num_ctx=num_ctx,
                seed=seed,
                write_text=args.write_text,
            )
        except Exception as e:
            print(f"  [{i:02d}/{len(files)}] FAIL {zpath.name}: {e}", flush=True)
            failures += 1
            continue
        rows.append(row)
        status = row["identity_lossless"]
        if status is False:
            failures += 1
            print(f"  [{i:02d}/{len(files)}] {zpath.name} -> SHA-256 DIVERSO", flush=True)
        elif status == "N/A":
            print(f"  [{i:02d}/{len(files)}] {zpath.name} -> DECOMPRESSO (hash ref assente)", flush=True)
        else:
            print(f"  [{i:02d}/{len(files)}] {zpath.name} -> OK LOSSLESS", flush=True)

    if rows:
        out_dir = RECON_DIR / args.model / args.doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "decompression_report.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nReport: {csv_path}")

    print(f"\nTotale: {len(rows)} completati, {failures} FAIL su {len(files)}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()

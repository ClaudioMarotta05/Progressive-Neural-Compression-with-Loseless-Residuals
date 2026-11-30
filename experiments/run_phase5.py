"""Fase 5: inferenza su un documento specifico tramite Ollama (solo Strategia B).

Supporta uno o tutti i modelli definiti in config/inference.yaml.
Gli output sono salvati in experiments/outputs/phase5/<model_id>/<doc_id>/.

Uso:
  python3 experiments/run_phase5.py --model all --doc-id finewiki_it_small_001
  python3 experiments/run_phase5.py --model model_1 --doc-id finewiki_it_medium_001 --chunk-words 160
  python3 experiments/run_phase5.py --model model_2 --doc-id finewiki_it_small_001 --tags B_30_anchor_preservation
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.prompts import build_prompt
from inference.runner import (
    generate_chunked_ollama,
    load_config,
    set_determinism,
)
from inference.corrections import compute_corrections, load_manifest_jsonl

BASE = Path(".")
OUTPUT_DIR = BASE / "experiments/outputs/phase5"


def discover_combinations(input_dir: Path, filter_tags: set[str] | None = None) -> list[dict]:
    """Trova le combinazioni della sola Strategia B per un documento."""
    combos = []
    for skel in sorted(input_dir.glob("*_skeleton.txt")):
        tag = skel.stem.replace("_skeleton", "")
        if filter_tags and tag not in filter_tags:
            continue
        parts = tag.split("_", 2)
        if len(parts) < 3:
            print(f"  WARN: tag malformato, salto: {tag}")
            continue
        strategy = parts[0]
        if strategy != "B":
            continue
        try:
            ratio = int(parts[1]) / 100
        except ValueError:
            print(f"  WARN: rapporto non valido in {tag}, salto")
            continue
        condition = parts[2]
        manifest = input_dir / f"{tag}_manifest.jsonl"
        if not manifest.exists():
            print(f"  WARN: manifest mancante per {tag}, salto")
            continue
        combos.append({
            "tag": tag,
            "strategy": strategy,
            "ratio": ratio,
            "condition": condition,
            "skeleton_path": skel,
            "manifest_path": manifest,
        })
    return combos


def process_combination(
    model_id: str,
    ollama_model: str,
    combo: dict,
    args,
    num_ctx: int,
    seed: int,
) -> dict:
    """Esegue inferenza + correzioni su una singola combinazione."""
    skeleton = combo["skeleton_path"].read_text(encoding="utf-8")
    manifest = load_manifest_jsonl(combo["manifest_path"])

    t0 = time.time()
    output = generate_chunked_ollama(
        model=ollama_model,
        strategy=combo["strategy"],
        skeleton=skeleton,
        build_prompt_fn=build_prompt,
        ratio=combo["ratio"],
        max_words_per_chunk=args.chunk_words,
        num_ctx=num_ctx,
        seed=seed,
        verbose=True,
    )
    dt = time.time() - t0

    corrections = compute_corrections(
        combo["strategy"], skeleton, output, manifest
    )

    n_filled = sum(1 for c in corrections if c["status"] == "filled")
    n_wrong_length = sum(1 for c in corrections if c["status"] == "wrong_length")
    n_not_filled = sum(1 for c in corrections if c["status"] == "not_filled")

    return {
        "model_id": model_id,
        "ollama_model": ollama_model,
        "strategy": combo["strategy"],
        "ratio": combo["ratio"],
        "condition": combo["condition"],
        "elapsed_sec": round(dt, 1),
        "output_text": output,
        "corrections": corrections,
        "n_gaps": len(manifest),
        "n_filled": n_filled,
        "n_wrong_length": n_wrong_length,
        "n_not_filled": n_not_filled,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all",
        help="model_1, model_2, ... oppure 'all'")
    parser.add_argument("--doc-id", default="finewiki_it_small_001",
        help="finewiki_it_small_001 | finewiki_it_medium_001 | finewiki_it_large_001")
    parser.add_argument("--chunk-words", type=int, default=160,
        help="Parole per chunk di inferenza (default 160 per contesti compatti)")
    parser.add_argument("--num-ctx", type=int, default=None,
        help="Context window per Ollama (se omesso, usa config/inference.yaml)")
    parser.add_argument("--quantize", default=None,
        help="(Ignorato con Ollama: la quantizzazione è nel modello GGUF)")
    parser.add_argument("--tags", nargs="*", default=None,
        help="Esegui solo questi tag (es. B_30_anchor_preservation)")
    args = parser.parse_args()

    input_dir = BASE / "experiments/outputs/phase2" / args.doc_id
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Nessuno scheletro in {input_dir}. "
            f"Esegui prima: python3 experiments/run_phase2.py --doc-id {args.doc_id}"
        )

    cfg = load_config(BASE / "config/inference.yaml")
    decoding_cfg = cfg.get("decoding", {})
    seed = int(decoding_cfg.get("seed", 42))
    set_determinism(seed)

    effective_num_ctx = (
        args.num_ctx
        if args.num_ctx is not None
        else decoding_cfg.get("num_ctx", 1024)
    )

    filter_tags = set(args.tags) if args.tags else None
    combos = discover_combinations(input_dir, filter_tags)
    if not combos:
        raise RuntimeError(
            f"Nessuna combinazione Strategia B trovata in {input_dir}. "
            f"Verifica che gli scheletri e i manifest di Fase 2 esistano."
        )
    print(f"Trovate {len(combos)} combinazioni (Strategia B) per doc={args.doc_id}.")
    print(f"Chunk words: {args.chunk_words} | num_ctx: {effective_num_ctx}")
    print()

    models = [m for m in cfg["models"] if args.model == "all" or m["id"] == args.model]
    if not models:
        raise ValueError(
            f"Nessun modello trovato con id={args.model} in config/inference.yaml"
        )

    for model_cfg in models:
        model_id = model_cfg["id"]
        ollama_model = model_cfg.get("ollama_model") or model_cfg.get("hf_id")
        if not ollama_model:
            raise ValueError(
                f"model_cfg per {model_id} non ha 'ollama_model' né 'hf_id'"
            )

        print(f"\n===== MODELLO {model_id}: {ollama_model} =====")

        model_out = OUTPUT_DIR / model_id / args.doc_id
        model_out.mkdir(parents=True, exist_ok=True)

        for i, combo in enumerate(combos, start=1):
            tag = combo["tag"]
            out_path = model_out / f"{tag}.json"
            if out_path.exists():
                print(f"[{i:02d}/{len(combos)}] SKIP {tag} (già fatto)")
                continue

            print(f"[{i:02d}/{len(combos)}] {tag}...", flush=True)
            try:
                record = process_combination(
                    model_id, ollama_model, combo, args, effective_num_ctx, seed
                )
            except Exception as e:
                print(f"  ERRORE su {tag}: {e}", flush=True)
                record = {
                    "model_id": model_id,
                    "ollama_model": ollama_model,
                    "strategy": combo["strategy"],
                    "ratio": combo["ratio"],
                    "condition": combo["condition"],
                    "error": str(e),
                }

            out_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            if "error" in record:
                print(f"  -> ERRORE salvato in {out_path}", flush=True)
            else:
                print(
                    f"  -> OK in {record['elapsed_sec']/60:.1f} min "
                    f"(filled={record['n_filled']}, "
                    f"wrong_len={record['n_wrong_length']}, "
                    f"not_filled={record['n_not_filled']} "
                    f"/ {record['n_gaps']})",
                    flush=True,
                )

        print(f"\nModello {model_id} completato. Output in: {model_out}")


if __name__ == "__main__":
    main()

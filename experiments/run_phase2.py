"""Fase 2: genera scheletri, manifest, oracle per uno o tutti i documenti in data/dev/.

Uso:
  python3 experiments/run_phase2.py                     # tutti i documenti
  python3 experiments/run_phase2.py --all               # esplicito: tutti
  python3 experiments/run_phase2.py --doc-id finewiki_it_small_001
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elision.generator import generate, load_config

BASE = Path(".")
RAW_DIR = BASE / "data/raw"
OUT_DIR = BASE / "experiments/outputs/phase2"

def process_document(doc_path: Path, config: dict, elision_cfg: dict) -> None:
    doc_id = doc_path.stem
    text = doc_path.read_text(encoding="utf-8")
    out_dir = OUT_DIR / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    conditions = elision_cfg["gap_generation"]["word_selection"]["conditions"]
    ratios = elision_cfg["ratios"]["values"]

    n_generated = 0
    n_skipped = 0
    for strategy in ("A", "B"):
        for ratio in ratios:
            for condition in conditions:
                tag = f"{strategy}_{int(ratio*100):02d}_{condition['name']}"
                if (out_dir / f"{tag}_skeleton.txt").exists() and \
                   (out_dir / f"{tag}_manifest.jsonl").exists() and \
                   (out_dir / f"{tag}_oracle.jsonl").exists():
                    n_skipped += 1
                    continue
                try:
                    skeleton, manifest, oracle, meta = generate(
                        text, doc_id, strategy, ratio, condition, config, BASE
                    )
                except FileNotFoundError as e:
                    print(f"  SKIP {condition['name']} (file mancante: {e})")
                    n_skipped += 1
                    continue
                (out_dir / f"{tag}_skeleton.txt").write_text(skeleton, encoding="utf-8")
                (out_dir / f"{tag}_manifest.jsonl").write_text(
                    "\n".join(json.dumps(m) for m in manifest), encoding="utf-8"
                )
                (out_dir / f"{tag}_oracle.jsonl").write_text(
                    "\n".join(json.dumps(o) for o in oracle), encoding="utf-8"
                )
                (out_dir / f"{tag}_meta.json").write_text(
                    json.dumps(meta, indent=2), encoding="utf-8"
                )
                n_generated += 1
                print(f"  Generato {tag}")

    print(f"  Totale: {n_generated} generati, {n_skipped} saltati")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-id", default=None,
        help="ID singolo (es. finewiki_it_small_001). Se omesso, processa tutti.")
    parser.add_argument("--all", action="store_true",
        help="Processa tutti i .txt in data/dev/")
    args = parser.parse_args()

    config = load_config(BASE / "config/base.yaml")
    elision_cfg = load_config(BASE / "config/elision.yaml")

    if args.doc_id:
        paths = [RAW_DIR / f"{args.doc_id}.txt"]
        if not paths[0].exists():
            print(f"ERRORE: {paths[0]} non trovato.")
            sys.exit(1)
    else:
        paths = sorted(RAW_DIR.glob("*.txt"))

    if not paths:
        print(f"ERRORE: nessun documento in {RAW_DIR}. Esegui prima prepare_corpora.py")
        sys.exit(1)

    print(f"Documenti da processare ({len(paths)}):")
    for p in paths:
        print(f"  - {p.stem}")
    print()

    for p in paths:
        print(f"\n=== {p.stem} ===")
        process_document(p, config, elision_cfg)

    print("\n✅ Fase 2 completata.")


if __name__ == "__main__":
    main()

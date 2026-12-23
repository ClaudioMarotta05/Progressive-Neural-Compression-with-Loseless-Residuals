# Protocollo Sperimentale v1.2 — Gap Compression (Pipeline Distribuita)

Stato: ATTIVO
Data: 2026-12-23
Sostituisce: `docs/PROTOCOL_v1.1.md` (congelato, valido per Fasi 0–7 locali HuggingFace)

## 1. Motivo dell'aggiornamento

In conformità con `docs/PROTOCOL_v1.1.md` §5, questa revisione formalizza i
parametri effettivamente usati nella pipeline distribuita Encoder/Decoder via
Ollama (`compress_only.py` / `decompress_only.py`) sui 10 documenti
`finewiki_it_small_001`…`010`, mantenendo invariato e tracciabile l'archivio
`v1.1` in `config/legacy_v1.1/`.

## 2. Modifiche rispetto a v1.1

### 2.1 Modelli (`config/inference.yaml`)
- `model_1`: `qwen2.5:1.5b` (~1.0 GB, backend Ollama, 360 archivi).
- `model_2`: `gemma3:1b` (~0.8 GB, backend Ollama, commit `57c4818`, 354 archivi).
- Decoding: `temperature=0.0`, `num_ctx=2048`, `num_gpu=-1`, `seed=42`, `--chunk-words 80`.
- Nota: `config/inference.yaml` nella snapshot precedente riportava erroneamente
  `qwen2.5:0.5b` come `model_2`; questo documento e il nuovo YAML correggono la
  discrepanza.

### 2.2 Strategie e tassi (`config/elision.yaml`)
- Strategia attiva nello scenario distribuito `.zip`: **solo B** (`placeholder: "[{n}]"`).
  Le coordinate dei gap sono ricostruite direttamente dai placeholder `[N]`, senza
  includere un `manifest.jsonl` separato nell'archivio. La Strategia A resta
  documentata in `strategies_legacy_v1_1` per i run locali Fasi 6–7.
- Tassi attivi: `[0.10, 0.40, 0.80]`.
- Saturazione strutturale: per `content_band` (rank 500–5000) e `function_only`
  (stopword), il tetto `|candidates| / W` è raggiunto già entro `0.40`; pertanto
  `n_gaps` coincide tra `0.40` e `0.80` su tutti i 10 documenti.
- Campi residui v1.0: `max_gap_length_words: 8` e `rng_call_order` non sono
  applicati dall'implementazione e sono marcati in `deprecated_v1_0` con
  `enforced: false`.

### 2.3 Scala e split (`config/base.yaml`)
- Scala eseguita: `small` (`target_words: 10_000`, `tolerance: 0.05`).
- Nota split: `finewiki_it_small_008` e `finewiki_it_small_010` appartengono a
  `data/holdout/manifest.json` ma risultano inclusi nella valutazione aggregata
  di `reconstructions/`. Per trasparenza metodologica i file `*_normalized.csv`
  espongono la colonna `split` (`dev` vs `holdout`) e `paired_comparison_summary.csv`
  riporta anche le metriche di sensibilità sui soli 8 documenti `dev`.

### 2.4 Metriche e normalizzazione (`config/metrics.yaml`)
- Nei file originali `summary_all_10_docs.csv`, `ratio_combined` e `baseline_comp`
  erano calcolati su `reconstructed_bytes` (che diverge da `orig_bytes_true` tra
  `-90` e `+267` byte su `model_1` e tra `-25` e `+23` byte su `model_2` in caso
  di `identity_lossless=False`).
- I file `*_normalized.csv` preservano tutte le colonne originali e aggiungono
  `orig_bytes_true`, `baseline_comp_true`, `byte_delta`, `ratio_combined_vs_orig`
  e `vs_baseline_true`.
- Nei confronti tra `model_1` e `model_2` usare sempre le **354 righe appaiate**
  (`paired_comparison_summary.csv`), escludendo finché non completati i 6 run
  mancanti `B_80_random_stratified` (`ppm`, `bwt`, `deflate`) di
  `finewiki_it_small_005` e `finewiki_it_small_006` in `model_2`
  (elencati in `missing_runs_model_2.csv`).

### 2.5 Determinismo cross-hardware e interpretazione di `word_fidelity_pct`
- A parità di `temperature=0.0` e `seed=42`, encoder e decoder su GPU diverse
  possono divergere in virgola mobile sui gap marcati `=`.
- Una `word_fidelity_pct` più alta su `gemma3:1b` (`99.9945%` vs `99.9249%` di
  `qwen2.5:1.5b`) **non** indica migliore qualità predittiva: riflette il fatto
  che `gemma3:1b` ottiene il 93.82% in meno di exact hit `=` (`840` vs `13.593`
  totali), spostando quasi tutto il testo nello stream correttivo esplicito `+testo`.

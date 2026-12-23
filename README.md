# Progressive Neural Compression with Lossless Residuals

![Protocol](https://img.shields.io/badge/protocol-v1.2-blue)
![Python](https://img.shields.io/badge/python-3.12-3776AB)
![Backend](https://img.shields.io/badge/inference-Ollama-black)
![Status](https://img.shields.io/badge/status-Fase%207%20completata-success)

Pipeline sperimentale per la **compressione neurale progressiva con residui lossless** su testi in lingua italiana, sviluppata per il corso di **Compressione Dati** — *Università degli Studi di Salerno*.

Il sistema elide progressivamente parole da un documento per produrre uno **scheletro testuale**, tenta di ricostruire i gap tramite un LLM locale/distribuito e codifica lo scarto necessario a garantire la fedeltà tramite codec lossless tradizionali (**PPM**, **BWT**, **Deflate**).

---

## Panoramica delle versioni del protocollo

Per preservare la tracciabilità sperimentale, il repository separa esplicitamente la pipeline distribuita attuale (**v1.2**) dalla pipeline locale precedente (**v1.1**):

| Aspetto | Protocollo v1.2 (attivo) | Protocollo v1.1 (legacy, `config/legacy_v1.1/`) |
| --- | --- | --- |
| **Backend inferenza** | Distribuito via **Ollama** | Locale via HuggingFace / PyTorch |
| **Modelli (`model_1` / `model_2`)** | `qwen2.5:1.5b` / `gemma3:1b` | `Qwen2.5-0.5B` / `Qwen2.5-1.5B` |
| **Strategia di elisione** | **Strategia B** (segnaposto atomico `[N]`) | Strategia A (elisione pura) e Strategia B (`[N]`) |
| **Ricostruzione / Container** | Ricostruzione basata su placeholder (senza manifest JSONL), `chunk_size = 80` | Container binario `gapcomp/1` con manifest JSONL |
| **Target di elisione** | `[0.10, 0.40, 0.80]` | `[0.10, 0.20, 0.30, 0.40, 0.50]` |
| **Output di riferimento** | `summary_all_10_docs_normalized.csv`, `paired_comparison_summary.csv` | `combined_summary.csv` (80 righe) |

---

## Dataset e protocollo sperimentale

* **Corpus:** `finewiki/it` — **30 documenti** suddivisi tra split `data/dev/` (**19** documenti) e `data/holdout/` (**11** documenti), sulle scale `small` (~10.000 parole), `medium` e `large`.
* **Set valutato in v1.2:** 10 documenti `small` (`finewiki_it_small_001` – `finewiki_it_small_010`).
* **Condizioni di selezione lessicale (4):** `random_stratified`, `function_only`, `content_band`, `anchor_preservation`.
* **Codec lossless (3):** `ppm`, `bwt`, `deflate`.
* **Copertura v1.2:** 360 run teorici per modello; confronto statistico eseguito sulle **354 coppie effettive** (`model_1` vs `model_2`). I 6 run mancanti su `model_2` (`B_80_random_stratified` su `finewiki_it_small_005` e `006` con codec `ppm`, `bwt` e `deflate`) sono tracciati in `experiments/outputs/reconstructions/model_2/missing_runs_model_2.csv`.

---

## Risultati sperimentali

### 1. Pipeline distribuita — Protocollo v1.2 (354 run appaiati, 10 documenti `small`)

Sui dataset normalizzati (`experiments/outputs/reconstructions/`), **`model_1` (`qwen2.5:1.5b`)** genera molti più *exact hit*, mentre **`model_2` (`gemma3:1b`)** ottiene una quota molto superiore di ricostruzioni `identity_lossless` mantenendo efficienza di compressione pressoché identica:

| Metrica aggregata (v1.2, 354 coppie) | `model_1` (`qwen2.5:1.5b`) | `model_2` (`gemma3:1b`) |
| --- | :---: | :---: |
| **Exact hit totali** | `13.593` | `840` |
| **Tasso `identity_lossless`** | `8,47%` | `63,56%` |
| **Fedeltà media** | — | `99,99%` |
| **Compression ratio combinato medio (PPM)** | `~0,325` | `~0,325` |
| **`vs_baseline` medio (PPM)** | `1,13×` | `1,13×` |

Estratto comparativo su **PPM** per target di elisione (`paired_comparison_summary.csv`):

| Target | Modello | Ratio combinato | `vs_baseline` | Exact hit medi | `identity_lossless` |
| :---: | --- | :---: | :---: | :---: | :---: |
| `0.10` | `model_1` (`qwen2.5:1.5b`) | `0.3141` | `1.0929` | `39.95` | `0.00%` |
| `0.10` | `model_2` (`gemma3:1b`) | `0.3142` | `1.0936` | `4.10` | `47.50%` |
| `0.80` | `model_1` (`qwen2.5:1.5b`) | `0.3253` | `1.1359` | — | — |
| `0.80` | `model_2` (`gemma3:1b`) | `0.3252` | `1.1356` | — | — |

Con `deflate`, i rapporti di compressione superano `0.40` su entrambi i modelli.

#### Grafici comparativi v1.2 (`experiments/outputs/plots/`)

**Compression ratio per codec e target di elisione**
![Compression ratio per codec e target](experiments/outputs/plots/01_compression_ratio_by_codec_and_target.png)

**Ratio per strategia di mascheramento (PPM)**
![Ratio per strategia di mascheramento PPM](experiments/outputs/plots/02_ratio_by_mask_strategy_ppm.png)

**Confronto exact hit vs fedeltà**
![Exact hits vs fidelity](experiments/outputs/plots/03_exact_hits_vs_fidelity.png)

**Heatmap dell'overhead rispetto alla baseline**
![Overhead vs baseline heatmap](experiments/outputs/plots/04_overhead_vs_baseline_heatmap.png)

---

### 2. Riferimento locale — Pipeline v1.1 / Fase 7 (`finewiki_it_small_001`)

I risultati storici della pipeline locale HuggingFace/PyTorch su `finewiki_it_small_001` (`combined_summary.csv`, 80 righe) confermano **PPM** come codec più efficiente e verifica `identity_lossless` al `100%` sul container `gapcomp/1`:

| Codec / Metrica | `model_1` (`Qwen2.5-0.5B`) | `model_2` (`Qwen2.5-1.5B`) |
| --- | :---: | :---: |
| **Ratio medio — PPM** | `0.3561` | `0.3559` |
| **Ratio medio — BWT** | `0.4043` | `0.4040` |
| **Ratio medio — Deflate** | `0.4961` | `0.4959` |
| **`vs_baseline` medio** | `1.761×` | `1.760×` |
| **`identity_lossless`** | `100%` | `100%` |
| **Token accuracy** | `0.78%` | `4.57%` |
| **Gap accuracy** | `0.45%` | `3.55%` |
| **BLEU medio** | `23.23` | `25.89` |
| **ROUGE-L medio** | `0.4932` | `0.5535` |

#### Grafici Fase 7 — 300 DPI (`experiments/outputs/phase7/figures/`)

**Compressione rispetto alla baseline**
![Compressione vs baseline](experiments/outputs/phase7/figures/01_compressione_vs_baseline.png)

**Fedeltà per ratio di elisione**
![Fedelta per ratio](experiments/outputs/phase7/figures/02_fedelta_per_ratio.png)

**Analisi degli errori per condizione**
![Errori per condizione](experiments/outputs/phase7/figures/03_errori_per_condizione.png)

**Controlli di protocollo**
![Controlli protocollo](experiments/outputs/phase7/figures/04_controlli_protocollo.png)

---

## Stato delle fasi

* **Fase 0–1:** Setup ambiente e definizione protocollo sperimentale — completate
* **Fase 2:** Generazione scheletri e strategie di elisione — completata
* **Fase 3–4:** Preparazione corpus `finewiki/it` (`dev` / `holdout`) e split — completate
* **Fase 5:** Inferenza LLM e ricostruzione gap — completata
* **Fase 6:** Compressione residui e packaging archivi (`ppm`, `bwt`, `deflate`) — completata
* **Fase 7:** Valutazione metriche di fedeltà, accuratezza, controlli di protocollo e grafici — completata

---

## Struttura del repository

```text
Progressive-Neural-Compression-with-Loseless-Residuals/
├── README.md
├── requirements.txt
├── pipeline.sh
├── struttura_progetto.txt
├── config/
│   ├── base.yaml
│   ├── elision.yaml
│   ├── inference.yaml
│   ├── metrics.yaml
│   ├── tokenizer.yaml
│   └── legacy_v1.1/
├── data/
│   ├── dev/
│   ├── holdout/
│   └── external/
├── elision/
│   ├── generator.py
│   └── tokenizer.py
├── inference/
├── compression/
│   ├── codecs.py
│   ├── container.py
│   └── residuals.py
├── evaluation/
├── experiments/
│   ├── prepare_corpora.py
│   ├── run_phase2.py
│   ├── run_phase5.py
│   ├── run_phase6.py
│   ├── run_phase7.py
│   ├── compress_only.py
│   ├── decompress_only.py
│   └── outputs/
│       ├── plots/
│       ├── phase7/figures/
│       └── reconstructions/
│           ├── paired_comparison_summary.csv
│           ├── model_1/summary_all_10_docs_normalized.csv
│           └── model_2/
│               ├── summary_all_10_docs_normalized.csv
│               └── missing_runs_model_2.csv
├── logs/
└── tests/
    ├── test_config_consistency.py
    ├── test_fase2.py
    ├── test_fase6.py
    └── test_fase7.py
```

---

## Installazione ed esecuzione (Protocollo v1.2)

### 1. Ambiente Python (3.12)

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Su **Linux** con GPU NVIDIA è possibile usare il supporto CUDA per gli esperimenti locali legacy; su **macOS** il backend Apple `mps` può presentare instabilità numeriche nella pipeline locale (mitigate forzando CPU `float32`).

### 2. Setup Ollama

```bash
ollama pull qwen2.5:1.5b
ollama pull gemma3:1b
```

### 3. Workflow principale

```bash
# Preparazione dei corpus
python experiments/prepare_corpora.py

# Generazione degli scheletri (Fase 2)
python experiments/run_phase2.py

# Compressione e decompressione (chunk size = 80)
python experiments/compress_only.py
python experiments/decompress_only.py

# Controllo coerenza configurazioni e test
pytest tests/test_config_consistency.py
```

È inoltre disponibile `pipeline.sh` nella root come script di orchestrazione.

---

## Limiti noti e note metodologiche

* **Run mancanti su `model_2`:** 6 configurazioni `B_80_random_stratified` (`finewiki_it_small_005` e `006`, codec `ppm`, `bwt`, `deflate`) non sono incluse nel confronto appaiato v1.2; tutte le statistiche aggregate riportate usano le **354 coppie** effettivamente disponibili (`missing_runs_model_2.csv`).
* **Differenze hardware e precisione:** piccole divergenze in virgola mobile tra architetture diverse possono influire sulla selezione dei gap e sulla riproducibilità bit-a-bit.
* **Prompting:** la pipeline richiede prompt *zero-shot* per ridurre il rischio di derive testuali durante la ricostruzione.
* **Saturazione lessicale:** alcune condizioni di selezione dei gap presentano saturazione strutturale ai target più elevati.
* **Coerenza `model_2`:** questo README adotta la mappatura ufficiale del Protocollo v1.2 (`model_1 = qwen2.5:1.5b`, `model_2 = gemma3:1b`).

# Progressive Neural Compression with Lossless Residuals

Sistema sperimentale di compressione testuale **scheletro + predizione neurale + residui lossless** sviluppato per il corso di **Compressione Dati** (Università degli Studi di Salerno).

L'idea centrale consiste nell'elidere selettivamente una frazione di parole da un documento per ottenere uno **scheletro** con segnaposto `[N]`, utilizzare un **Large Language Model (LLM)** locale tramite Ollama per predire i token mancanti e memorizzare esclusivamente uno stream compatto di **residui** (`=` per gli *exact hit* del modello, `+testo` per le correzioni), comprimendo infine entrambi gli stream con algoritmi classici (`PPM`, `BWT`, `Deflate`).

---

## Architettura della Pipeline

Il repository supporta due modalità operative:
1. **Pipeline completa locale (Fasi 1–5):** esecuzione end-to-end su singola macchina.
2. **Scenario distribuito Encoder / Decoder (Compressione & Decompressione separata):**
   * **Lato Mittente / Encoder (`compress_only.py`):** genera lo scheletro, esegue l'inferenza LLM locale, calcola i residui lossless (`=` / `+testo`) e impacchetta gli stream compressi in archivi `.zip` minimali (`skeleton.<algo>`, `residuals.<algo>`, `meta.json`) senza trasmettere né il testo originale né le predizioni del modello.
   * **Lato Destinatario / Decoder (`decompress_only.py`):** estrae e decomprime gli stream dallo `.zip`, ricostruisce le coordinate dei gap (dai `manifest.jsonl` di Fase 2 o direttamente dai segnaposto `[N]`), esegue localmente l'inferenza tramite Ollama con cache per combinazione (`_pred_cache`), applica i residui per risolvere i gap `=` e `+testo` e rigenera il documento `.txt` completo.

---

## Requisiti e Installazione

* **Python:** 3.11+ (testato su Linux e macOS Apple Silicon)
* **Ollama:** server locale attivo su `http://localhost:11434`

```bash
# 1. Creazione e attivazione ambiente virtuale
python3 -m venv ~/venvs/gap-compression
source ~/venvs/gap-compression/bin/activate

# 2. Installazione dipendenze Python
pip install -r requirements.txt

# 3. Avvio servizio Ollama e download dei modelli configurati (config/inference.yaml)
ollama serve &
ollama pull qwen2.5:1.5b   # model_1 (~1.0 GB)
ollama pull gemma3:1b      # model_2 (~0.8 GB)
```

---

## Riproduzione Passo dopo Passo

### Step 1 — Preparazione del corpus e generazione degli scheletri (Fasi 1–2)

Genera i 10 documenti di test italiani (`finewiki_it_small_001` … `finewiki_it_small_010`, ~10.000 parole ciascuno), le liste lessicali esterne e gli scheletri/manifest per tutte le strategie e i tassi di elisione (`0.1`, `0.4`, `0.8`):

```bash
source ~/venvs/gap-compression/bin/activate

python experiments/prepare_corpora.py
ls data/external/it_*.txt >/dev/null 2>&1 || python experiments/build_external_lists.py
python experiments/run_phase2.py --all
```

### Step 2 — Decompressione distribuita degli archivi `.zip`

Posizionare gli archivi `.zip` generati dall'encoder in `experiments/outputs/containers/<model_id>/<doc_id>/` ed eseguire `experiments/decompress_only.py` con finestra di contesto allineata all'encoder (`--chunk-words 80`):

```bash
# Decompressione singolo documento con salvataggio dei .txt ricostruiti
python experiments/decompress_only.py --model model_1 --doc-id finewiki_it_small_001 --write-text

# Esecuzione batch su tutti i documenti disponibili per model_1 e model_2 (macOS caffeinate)
caffeinate -i bash -c '
for m in model_1 model_2; do
  for d in experiments/outputs/containers/$m/finewiki_it_small_*; do
    [ -d "$d" ] || continue
    doc=$(basename "$d")
    [ -f "experiments/outputs/reconstructions/$m/$doc/decompression_report.csv" ] && continue
    python experiments/decompress_only.py --model "$m" --doc-id "$doc" --write-text
  done
done
'
```

> **Nota sulla cache delle predizioni:** per ogni documento, le 12 combinazioni (4 condizioni di selezione × 3 tassi di elisione) vengono inferite una sola volta e salvate in `_pred_cache/`, venendo poi riutilizzate istantaneamente per tutti e tre i codec (`ppm`, `bwt`, `deflate`). Inoltre, se una combinazione presenta `0` exact hit (`=`), l'inferenza Ollama viene saltata automaticamente.

### Step 3 — Aggregazione dei report e verifica della fedeltà testuale

Unisce i `decompression_report.csv` dei 10 documenti in un unico file `summary_all_10_docs.csv` per ciascun modello, calcolando anche la percentuale di fedeltà testuale (`word_fidelity_pct`) rispetto ai documenti originali in `data/raw/`:

```bash
PYTHONPATH=. python -c "
import pandas as pd
from difflib import SequenceMatcher
from pathlib import Path

for model in ['model_1', 'model_2']:
    files = sorted(Path(f'experiments/outputs/reconstructions/{model}').glob('finewiki_it_small_*/decompression_report.csv'))
    if not files:
        continue
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    word_accs = []
    for _, row in df.iterrows():
        orig = Path(f'data/raw/{row[\"doc_id\"]}.txt').read_text(encoding='utf-8').split()
        rec_path = Path(f'experiments/outputs/reconstructions/{model}/{row[\"doc_id\"]}/{row[\"tag\"]}.{row[\"algorithm\"]}.txt')
        rec = rec_path.read_text(encoding='utf-8').split()
        sm = SequenceMatcher(None, orig, rec, autojunk=False)
        matched = sum(i2 - i1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag == 'equal')
        word_accs.append(round(matched / len(orig) * 100, 4))
    df['word_fidelity_pct'] = word_accs
    out = Path(f'experiments/outputs/reconstructions/{model}/summary_all_10_docs.csv')
    df.to_csv(out, index=False)
    print(f'[{model}] Aggregati {df[\"doc_id\"].nunique()} documenti ({len(df)} righe) -> {out}')
"
```

---

## Risultati Sperimentali (Dataset `small`, 10 documenti)

Confronto delle metriche medie aggregate tra **`model_1` (`qwen2.5:1.5b`, 360 archivi)** e **`model_2` (`gemma3:1b`, 354 archivi)** con `--chunk-words 80`:

| Algoritmo | Target Elisione | `model_1` Ratio (`qwen2.5:1.5b`) | `model_2` Ratio (`gemma3:1b`) | `vs_baseline` (`model_2`) | Exact Hits `=` (`model_2`) | Fedeltà `model_1` | Fedeltà `model_2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PPM** | `0.1` | **0.3141** | **0.3143** | 1.0936× | 4.10 | 99.9477% | **99.9922%** |
| **PPM** | `0.4` | 0.3352 | 0.3351 | 1.1659× | 2.03 | 99.8977% | **99.9926%** |
| **PPM** | `0.8` | 0.3276 | 0.3252 | 1.1356× | 0.92 | 99.9293% | **99.9988%** |
| **BWT** | `0.1` | 0.3525 | 0.3529 | 1.0887× | 4.10 | 99.9477% | **99.9922%** |
| **BWT** | `0.4` | 0.3770 | 0.3771 | 1.1630× | 2.03 | 99.8977% | **99.9926%** |
| **BWT** | `0.8` | 0.3680 | 0.3657 | 1.1318× | 0.92 | 99.9293% | **99.9988%** |
| **Deflate** | `0.1` | 0.3928 | 0.3931 | 1.0983× | 4.10 | 99.9477% | **99.9922%** |
| **Deflate** | `0.4` | 0.4218 | 0.4217 | 1.1779× | 2.03 | 99.8977% | **99.9926%** |
| **Deflate** | `0.8` | 0.4125 | 0.4097 | 1.1483× | 0.92 | 99.9293% | **99.9988%** |

### Principali Evidenze Empiriche

1. **Gerarchia dei compressori e punto di ottimo:** su entrambi i modelli si conferma l'ordinamento **PPM < BWT < Deflate**, con il miglior rapporto di compressione raggiunto al **10% di elisione (`0.1`)** (`~0.314` con PPM). A tassi più elevati (`0.4`), la crescita dello stream correttivo `+testo` supera il risparmio ottenuto sullo scheletro.
2. **Overhead strutturale vs capacità predittiva:** con modelli leggeri (~1B–1.5B parametri), il costo sintattico dei segnaposto `[N]` nello scheletro e dei residui espliciti mantiene il rapporto combinato ~9%–18% al di sopra della compressione diretta del file originale (`vs_baseline` tra `1.0887` e `1.1779`).
3. **Determinismo cross-hardware (Linux vs Apple Silicon Metal):** pur fissando `temperature=0.0` e `seed=42`, l'esecuzione dell'encoder e del decoder su architetture GPU diverse introduce micro-differenze di arrotondamento in virgola mobile sui gap `=` (fedeltà media del **99,93%** su `qwen2.5:1.5b`, che sale al **99,995%** su `gemma3:1b` grazie al minor numero di `=`). Per garantire l'identità bit-a-bit (`SHA-256`) cross-platform senza vincolare l'hardware occorre includere le predizioni nel container, mentre trasmettere solo `skeleton + residuals` in `.zip` massimizza la compattezza a fronte di una ricostruzione quasi-lossless tra macchine eterogenee.

---

## Struttura Principale del Repository

* `config/inference.yaml` — Configurazione dei modelli Ollama (`model_1`, `model_2`) e parametri di decodifica.
* `compression/` — Implementazione dei codec (`ppm`, `bwt`, `deflate`) e gestione dei container.
* `experiments/prepare_corpora.py` — Estrazione e normalizzazione dei documenti di test da `finewiki/it`.
* `experiments/run_phase2.py` — Generazione degli scheletri bucati e dei `manifest.jsonl`.
* `experiments/compress_only.py` — Generazione degli archivi `.zip` (`skeleton` + `residuals`).
* `experiments/decompress_only.py` — Decompressione distribuita degli archivi `.zip` tramite Ollama e verifica `SHA-256`.
* `experiments/outputs/reconstructions/model_1/summary_all_10_docs.csv` — Risultati aggregati `qwen2.5:1.5b`.
* `experiments/outputs/reconstructions/model_2/summary_all_10_docs.csv` — Risultati aggregati `gemma3:1b`.


### Grafici Comparativi (`model_1` vs `model_2`)

![Compression Ratio per Codec e Target](experiments/outputs/plots/01_compression_ratio_by_codec_and_target.png)
![Strategie di Mascheramento su PPM](experiments/outputs/plots/02_ratio_by_mask_strategy_ppm.png)
![Exact Hits vs Fedeltà Cross-Hardware](experiments/outputs/plots/03_exact_hits_vs_fidelity.png)
![Heatmap Overhead vs Baseline PPM](experiments/outputs/plots/04_overhead_vs_baseline_heatmap.png)

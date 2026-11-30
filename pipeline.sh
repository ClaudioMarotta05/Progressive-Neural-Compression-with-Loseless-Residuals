#!/usr/bin/env bash
# Pipeline: comprime/decomprime/valuta i documenti small.
# Inferenza via Ollama. Preparazione Fase 0-2 prima dell'elenco documenti.
set -o pipefail
set -u

BASE="$(cd "$(dirname "$0")" && pwd)"
cd "$BASE" || { echo "ERRORE cd"; exit 1; }

export OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
export PYTHONUNBUFFERED=1

LOG="pipeline_run.log"
mkdir -p logs
exec > >(tee -a "$LOG") 2>&1

VENV_DIR=".venv"
REQ_FILE="requirements.in"
[ ! -f "$REQ_FILE" ] && [ -f "requirements.txt" ] && REQ_FILE="requirements.txt"

echo "============================================="
echo " Pipeline progetto compressione (Ollama - SMALL)"
echo " Log: $LOG | Data: $(date)"
echo " Ollama URL: $OLLAMA_URL"
echo "============================================="

# ---------------------------------------------------------------------------
# 1) Virtual environment
# ---------------------------------------------------------------------------
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/3] Virtual environment '$VENV_DIR' non trovato: creazione..."
    python3 -m venv "$VENV_DIR" || { echo "ERRORE: impossibile creare $VENV_DIR"; exit 1; }
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" || { echo "ERRORE: impossibile attivare $VENV_DIR"; exit 1; }
export PATH="$BASE/$VENV_DIR/bin:$PATH"
PY="$BASE/$VENV_DIR/bin/python"
[ -x "$PY" ] || { echo "ERRORE: eseguibile Python non trovato in $PY"; exit 1; }
echo "[1/3] Virtual environment attivo: $PY"

# ---------------------------------------------------------------------------
# 2) Pacchetti Python necessari
# ---------------------------------------------------------------------------
echo "[2/3] Controllo pacchetti Python (yaml, requests, pyppmd, scipy, sacrebleu, rouge_score, pytest)..."
check_pkgs() {
    "$PY" - <<'PYEOF' >/dev/null 2>&1
import importlib
mods = ["yaml", "requests", "pyppmd", "scipy", "sacrebleu", "rouge_score", "pytest"]
for m in mods:
    importlib.import_module(m)
PYEOF
}
if ! check_pkgs; then
    if [ ! -f "$REQ_FILE" ]; then
        echo "ERRORE: pacchetti mancanti e file $REQ_FILE non trovato."
        exit 1
    fi
    echo "[2/3] Pacchetti mancanti: installazione da $REQ_FILE..."
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r "$REQ_FILE" || { echo "ERRORE: installazione fallita"; exit 1; }
    check_pkgs || { echo "ERRORE: pacchetti ancora mancanti dopo l'installazione"; exit 1; }
fi
echo "[2/3] Pacchetti Python pronti."

# ---------------------------------------------------------------------------
# 3) Ollama: comando, server, modelli
# ---------------------------------------------------------------------------
ollama_api_ready() {
    curl -sf --max-time 3 "${OLLAMA_URL}/api/tags" >/dev/null 2>&1
}

ollama_server_running() {
    pgrep -f "(^|/)ollama(\s|$).*serve" >/dev/null 2>&1
}

ensure_ollama() {
    if ! command -v ollama >/dev/null 2>&1; then
        echo "[3/3] Ollama non trovato: installazione in corso..."
        if ! command -v curl >/dev/null 2>&1; then
            echo "ERRORE: curl non trovato. Installa Ollama manualmente: https://ollama.com"
            exit 1
        fi
        curl -fsSL https://ollama.com/install.sh | sh || {
            echo "ERRORE: installazione di Ollama fallita."
            echo "Installa manualmente: https://ollama.com/download"
            exit 1
        }
    fi

    if ollama_api_ready; then
        echo "[3/3] Ollama server già attivo e rispondente su ${OLLAMA_URL}"
        return 0
    fi

    if [[ "$OLLAMA_URL" != *"localhost"* && "$OLLAMA_URL" != *"127.0.0.1"* ]]; then
        echo "ERRORE: Ollama non risponde su ${OLLAMA_URL} (server remoto)."
        echo "Avvia Ollama sulla macchina remota e riprova."
        exit 1
    fi

    if ollama_server_running; then
        echo "[3/3] Processo 'ollama serve' già in esecuzione: attendo che l'API risponda senza rilanciarlo..."
        for _ in $(seq 1 20); do
            sleep 1
            if ollama_api_ready; then
                echo "[3/3] Ollama server pronto su ${OLLAMA_URL}"
                return 0
            fi
        done
        echo "ERRORE: 'ollama serve' è già attivo ma non risponde su ${OLLAMA_URL}. Controlla logs/ollama_serve.log o riavvia il servizio manualmente."
        exit 1
    fi

    echo "[3/3] Ollama server non attivo: avvio in background..."
    nohup ollama serve > logs/ollama_serve.log 2>&1 &
    for _ in $(seq 1 20); do
        sleep 1
        if ollama_api_ready; then
            echo "[3/3] Ollama server avviato."
            return 0
        fi
    done
    echo "ERRORE: Ollama non risponde dopo 20 secondi. Vedi logs/ollama_serve.log"
    exit 1
}

ensure_ollama_models() {
    local models
    models=$("$PY" - <<'PYEOF' 2>/dev/null || true
import yaml
from pathlib import Path
try:
    cfg = yaml.safe_load(Path("config/inference.yaml").read_text())
    for m in cfg.get("models", []):
        name = m.get("ollama_model") or m.get("hf_id")
        if name:
            print(name)
except Exception:
    pass
PYEOF
)
    if [ -z "$models" ]; then
        echo "WARN: nessun modello in config/inference.yaml (ollama_model/hf_id)."
        return 0
    fi

    local installed
    installed=$(ollama list 2>/dev/null | awk 'NR>1 {print $1}' || true)
    while IFS= read -r m; do
        [ -z "$m" ] && continue
        if printf '%s\n' "$installed" | grep -qxF "$m"; then
            echo "    modello '$m' già presente"
        else
            echo "    scarico modello '$m' (può richiedere minuti)..."
            ollama pull "$m" || {
                echo "ERRORE: impossibile scaricare '$m'"
                exit 1
            }
        fi
    done <<< "$models"
}

# ---------------------------------------------------------------------------
# Parsing argomenti
# ---------------------------------------------------------------------------
MODE="${1:-menu}"
[[ "${1:-}" =~ ^(menu|compress|decompress|evaluate)$ ]] && shift || true

MODEL="all"
DOC_ID="small"
CHUNK_WORDS=80
ALGORITHMS=("deflate" "bwt" "ppm")
TAG=""
FORCE_PREP=false
SKIP_PREP=false
SKIP_INFERENCE=false
SHOW_MENU=true

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)          MODEL="$2"; shift 2 ;;
        --doc-id)         DOC_ID="$2"; shift 2 ;;
        --chunk-words)    CHUNK_WORDS="$2"; shift 2 ;;
        --ollama-url)     export OLLAMA_URL="$2"; shift 2 ;;
        --algorithms)
            shift; ALGORITHMS=()
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do ALGORITHMS+=("$1"); shift; done ;;
        --tag)            TAG="$2"; shift 2 ;;
        --force-prep)     FORCE_PREP=true; shift ;;
        --skip-prep)      SKIP_PREP=true; shift ;;
        --skip-inference) SKIP_INFERENCE=true; shift ;;
        --no-menu)        SHOW_MENU=false; shift ;;
        --help|-h)
            echo "Uso: $0 [menu|compress|decompress|evaluate] [opzioni]"
            echo "  --doc-id small | all | <id_small>"
            echo "  --model all | <id>"
            echo "  --chunk-words N"
            echo "  --ollama-url URL (default: http://localhost:11434)"
            echo "  --algorithms deflate bwt ppm"
            echo "  --tag TAG"
            echo "  --force-prep | --skip-prep | --skip-inference"
            echo "  --no-menu"
            exit 0 ;;
        *) echo "Argomento sconosciuto: $1"; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
draw_progress() {
    local current="$1" total="$2" label="$3" width=30
    [ "$total" -le 0 ] && return 0
    local pct=$(( current * 100 / total ))
    local filled=$(( current * width / total ))
    local empty=$(( width - filled ))
    local bar_done="" bar_todo=""
    [ "$filled" -gt 0 ] && bar_done=$(printf "%${filled}s" "" | tr ' ' '#')
    [ "$empty" -gt 0 ]  && bar_todo=$(printf "%${empty}s" "" | tr ' ' '-')
    printf "\r[%s%s] %d%% (%d/%d) - %s" "$bar_done" "$bar_todo" "$pct" "$current" "$total" "$label"
    [ "$current" -eq "$total" ] && echo ""
}

run() {
    echo ""; echo ">>> $*"
    "$@"
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo ""; echo "!!! COMANDO FALLITO (exit $rc): $*"
        echo "!!! Pipeline interrotta. Vedi $LOG"
        exit $rc
    fi
}

# ---------------------------------------------------------------------------
# Menu interattivo
# ---------------------------------------------------------------------------
if [ "$SHOW_MENU" = true ] && [ -t 0 ]; then
    default_choice="1"
    case "$MODE" in
        compress)   default_choice="1" ;;
        decompress) default_choice="2" ;;
        evaluate)   default_choice="3" ;;
    esac
    echo ""
    echo "--- MENU PIPELINE ---"
    echo "1) Comprimi"
    echo "2) Decomprimi"
    echo "3) Valuta"
    echo "4) Esci"
    read -rp "Scelta [default: $default_choice]: " ch || ch="$default_choice"
    ch="${ch:-$default_choice}"
    case "$ch" in
        1) MODE="compress" ;;
        2) MODE="decompress" ;;
        3) MODE="evaluate" ;;
        4) echo "Uscita."; exit 0 ;;
        *) echo "Scelta non valida"; exit 1 ;;
    esac
    read -rp "Modello [default: $MODEL]: " m || m=""
    [[ -n "${m:-}" ]] && MODEL="$m"
    read -rp "Documento (small | all | finewiki_it_small_001) [default: $DOC_ID]: " d || d=""
    [[ -n "${d:-}" ]] && DOC_ID="$d"
    if [ "$MODE" = "compress" ]; then
        read -rp "Parole per chunk [default: $CHUNK_WORDS]: " c || c=""
        [[ -n "${c:-}" ]] && CHUNK_WORDS="$c"
        read -rp "Forzare preparazione Fase 0-2? [s/N]: " p || p=""
        [[ "${p:-}" =~ ^[sS]$ ]] && FORCE_PREP=true
    fi
fi

# ===========================================================================
# PREPARAZIONE (solo compress, PRIMA di elencare documenti)
# ===========================================================================
if [ "$MODE" = "compress" ]; then
    need_prep=$FORCE_PREP
    if ! $FORCE_PREP && ! $SKIP_PREP; then
        if ! compgen -G "data/raw/*small*.txt" >/dev/null 2>&1 || \
           ! compgen -G "data/external/it_*.txt" >/dev/null 2>&1; then
            need_prep=true
        fi
    fi

    if $need_prep && ! $SKIP_PREP; then
        echo ""
        echo "============================================="
        echo " PREPARAZIONE FASE 0-2 (SOLO SMALL)"
        echo "============================================="

        echo ""
        echo ">>> [Fase 0a] Download corpora (finewiki/it - small)"
        echo "    ATTENZIONE: può richiedere minuti e diversi GB di RAM."
        if ! compgen -G "data/raw/*small*.txt" >/dev/null 2>&1; then
            run "$PY" experiments/prepare_corpora.py
        else
            echo "    corpora small già presenti, salto"
        fi

        echo ""
        echo ">>> [Fase 0b] Liste esterne (stopword, frequenza, IDF)"
        if ! compgen -G "data/external/it_*.txt" >/dev/null 2>&1; then
            run "$PY" experiments/build_external_lists.py
        else
            echo "    liste esterne già presenti, salto"
        fi

        echo ""
        echo ">>> [Fase 1] Test coerenza configurazioni"
        run "$PY" -m pytest tests/test_config_consistency.py -q

        echo ""
        echo ">>> [Fase 2] Scheletri, manifest, oracle"
        if ! compgen -G "experiments/outputs/phase2/*small*/*_skeleton.txt" >/dev/null 2>&1; then
            run "$PY" experiments/run_phase2.py --all
        else
            echo "    scheletri small già presenti, salto"
        fi
        run "$PY" experiments/validate_phase2.py
        run "$PY" -m pytest tests/test_fase2.py -q

        echo ""
        echo "✅ Preparazione completata."
    fi
fi

# ===========================================================================
# Elenco documenti small (dopo la preparazione)
# ===========================================================================
ALL_SMALL_DOCS=()
if [ -d "data/raw" ]; then
    mapfile -t ALL_SMALL_DOCS < <(find data/raw -maxdepth 1 -name "*small*.txt" -printf "%f\n" | sed 's/\.txt$//' | sort)
fi

DOC_IDS=()
if [ "$DOC_ID" = "all" ] || [ "$DOC_ID" = "small" ]; then
    DOC_IDS=("${ALL_SMALL_DOCS[@]:-}")
else
    DOC_IDS=("$DOC_ID")
fi
num_docs="${#DOC_IDS[@]}"
num_all_docs="${#ALL_SMALL_DOCS[@]}"

echo ""
echo "=== RIEPILOGO FILE SMALL RILEVATI ==="
echo "File small in data/raw/ ($num_all_docs):"
[ "$num_all_docs" -eq 0 ] && echo "  (nessun file *small*.txt)"
for f in "${ALL_SMALL_DOCS[@]:-}"; do [ -n "$f" ] && echo "  - $f.txt"; done
echo ""
echo "Documenti selezionati ($num_docs):"
if [ "$num_docs" -eq 0 ]; then
    echo "  (nessuno)"
else
    for d in "${DOC_IDS[@]:-}"; do
        [ -z "$d" ] && continue
        skel_count=$(find "experiments/outputs/phase2/$d" -name "*_skeleton.txt" 2>/dev/null | wc -l)
        cont_count=$(find "experiments/outputs/containers" -path "*/$d/*.gapcomp" 2>/dev/null | wc -l)
        echo "  - $d | scheletri phase2: $skel_count | container: $cont_count"
    done
fi
echo "===================================="
echo ""

if [ "$num_docs" -eq 0 ]; then
    echo "ERRORE: nessun documento small disponibile in data/raw/."
    echo "Controlla data/raw/ o lancia prepare_corpora.py."
    exit 1
fi

# ===========================================================================
# Compressione
# ===========================================================================
if [ "$MODE" = "compress" ]; then
    ensure_ollama
    echo "    Modelli Ollama richiesti da config/inference.yaml:"
    ensure_ollama_models

    total_docs="$num_docs"; idx=0
    for DOC in "${DOC_IDS[@]}"; do
        idx=$((idx + 1))
        echo ""
        echo "============================================="
        echo " DOCUMENTO $idx/$total_docs: $DOC"
        echo "============================================="
        draw_progress "$((idx - 1))" "$total_docs" "Avvio $DOC"

        if ! compgen -G "experiments/outputs/phase2/$DOC/*_skeleton.txt" >/dev/null 2>&1; then
            run "$PY" experiments/run_phase2.py --doc-id "$DOC"
        else
            echo "Scheletri già presenti per $DOC, salto run_phase2.py"
        fi

        if ! $SKIP_INFERENCE; then
            echo "[Inferenza] $DOC (modello: $MODEL, chunk: $CHUNK_WORDS)"
            run "$PY" experiments/run_phase5.py --model "$MODEL" --doc-id "$DOC" \
                --chunk-words "$CHUNK_WORDS"
        fi

        echo "[Compressione container] $DOC"
        run "$PY" experiments/compress_only.py --model "$MODEL" --doc-id "$DOC" \
            --algorithms "${ALGORITHMS[@]}"

        draw_progress "$idx" "$total_docs" "Completato $DOC"
    done

    echo ""
    echo "✅ COMPRESSIONE COMPLETATA"
    echo "Container in: experiments/outputs/containers/"
    exit 0
fi

# ===========================================================================
# Decompressione
# ===========================================================================
if [ "$MODE" = "decompress" ]; then
    found=false; total_docs="$num_docs"; idx=0
    for DOC in "${DOC_IDS[@]}"; do
        idx=$((idx + 1))
        draw_progress "$((idx - 1))" "$total_docs" "Decompressione $DOC"
        if [ "$MODEL" = "all" ]; then
            for d in experiments/outputs/containers/*/; do
                [ -d "$d" ] || continue
                m="$(basename "$d")"
                in_dir="experiments/outputs/containers/$m/$DOC"
                [ -d "$in_dir" ] || continue
                compgen -G "$in_dir/*.gapcomp" >/dev/null 2>&1 || continue
                found=true
                run "$PY" experiments/decompress_only.py --model "$m" --doc-id "$DOC" \
                    --algorithms "${ALGORITHMS[@]}" --write-text
            done
        else
            in_dir="experiments/outputs/containers/$MODEL/$DOC"
            [ -d "$in_dir" ] || { echo "Nessun container per $MODEL/$DOC (skip)"; continue; }
            compgen -G "$in_dir/*.gapcomp" >/dev/null 2>&1 || { echo "Nessun .gapcomp in $in_dir (skip)"; continue; }
            found=true
            run "$PY" experiments/decompress_only.py --model "$MODEL" --doc-id "$DOC" \
                --algorithms "${ALGORITHMS[@]}" --write-text
        fi
        draw_progress "$idx" "$total_docs" "Completato $DOC"
    done
    $found || { echo "ERRORE: nessun container trovato"; exit 1; }
    echo "✅ DECOMPRESSIONE COMPLETATA"
    exit 0
fi

# ===========================================================================
# Valutazione
# ===========================================================================
if [ "$MODE" = "evaluate" ]; then
    draw_progress 0 1 "Valutazione"
    run "$PY" experiments/run_phase7.py --model "$MODEL"
    draw_progress 1 1 "Valutazione completata"
    exit 0
fi

echo "Modalità sconosciuta: $MODE"; exit 1
```[cite: 6]

Se avevi già lanciato più istanze di `pipeline.sh` o `ollama serve` in precedenza, ti conviene chiudere eventuali `ollama serve` orfani prima di far partire la pipeline pulita (`pkill -f "ollama serve"`).

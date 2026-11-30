"""Allineamento deterministico su token tra scheletro e output del modello (A e B)."""
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from elision.tokenizer import tokenize, tokenize_with_placeholders

_PLACEHOLDER_RE = re.compile(r"^\[(\d+)\]$")


def _detect_token_index_mode(
    strategy: str, skeleton: str, skel_tokens: list, manifest: list[dict]
) -> bool:
    """Rileva automaticamente se skeleton_pos è un indice di token (True) o di caratteri (False)."""
    if not manifest:
        return True

    if strategy == "B":
        return all(
            0 <= g["skeleton_pos"] < len(skel_tokens)
            and skel_tokens[g["skeleton_pos"]].text == f"[{g['n_removed']}]"
            for g in manifest
        )

    removed_before = 0
    for g in manifest:
        if g["skeleton_pos"] != g["orig_token_start"] - removed_before:
            return False
        removed_before += g["orig_token_end"] - g["orig_token_start"] + 1
    return True


def _gap_word_positions(
    strategy: str, skeleton: str, skel_tokens: list, manifest: list[dict]
) -> list[int]:
    """Converte skeleton_pos di ogni gap nella posizione (tra parole) dentro skel_words."""
    is_tok_idx = _detect_token_index_mode(strategy, skeleton, skel_tokens, manifest)

    words_before_tok = [0] * (len(skel_tokens) + 1)
    for idx, t in enumerate(skel_tokens):
        words_before_tok[idx + 1] = words_before_tok[idx] + (1 if t.is_word else 0)

    positions: list[int] = []
    for g in manifest:
        pos = g["skeleton_pos"]
        if is_tok_idx:
            clamped = max(0, min(pos, len(skel_tokens)))
            positions.append(words_before_tok[clamped])
        else:
            positions.append(sum(1 for t in skel_tokens if t.is_word and t.start < pos))
    return positions


def _extract_replace_new_words(
    skel_slice: list[str], out_slice: list[str]
) -> list[str]:
    """Estrae da out_slice le parole nuove rispetto a skel_slice (case-insensitive)."""
    skel_counts = Counter(w.lower() for w in skel_slice)
    new_words: list[str] = []
    for w in out_slice:
        wl = w.lower()
        if skel_counts[wl] > 0:
            skel_counts[wl] -= 1
        elif not _PLACEHOLDER_RE.match(w):
            new_words.append(w)
    return new_words


def _mark_unfilled_placeholders_b(
    skel_words: list[str],
    out_words: list[str],
    gap_wpos: list[int],
    manifest: list[dict],
) -> set[int]:
    """Individua quali gap_idx di Strategia B hanno ancora [N] intatto nell'output."""
    # Mappa ogni posizione parola in skel_words -> posizioni parola in out_words via equal blocks
    sm = SequenceMatcher(
        None,
        [w.lower() for w in skel_words],
        [w.lower() for w in out_words],
        autojunk=False,
    )
    skel_to_out: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                skel_to_out[i1 + offset] = j1 + offset

    # Nota: out_words filtra is_word, quindi i placeholder [N] vanno cercati sui token
    return set()


def compute_corrections(
    strategy: str,
    skeleton: str,
    output: str,
    manifest: list[dict],
) -> list[dict]:
    """Estrae le parole inferite per ciascun gap allineando skel_words -> out_words."""
    if strategy not in ("A", "B"):
        raise ValueError(f"Strategia sconosciuta: {strategy!r}")

    skel_tokens = (
        tokenize_with_placeholders(skeleton) if strategy == "B" else tokenize(skeleton)
    )
    out_tokens = tokenize_with_placeholders(output)

    skel_words = [t.text for t in skel_tokens if t.is_word]
    out_words = [t.text for t in out_tokens if t.is_word]

    skel_lower = [w.lower() for w in skel_words]
    out_lower = [w.lower() for w in out_words]

    gap_wpos = _gap_word_positions(strategy, skeleton, skel_tokens, manifest)
    sm = SequenceMatcher(None, skel_lower, out_lower, autojunk=False)
    opcodes = sm.get_opcodes()

    # Controllo per Strategia B: quali [N] sono ancora presenti letteralmente vicino al contesto
    leftover_tokens = [t for t in out_tokens if _PLACEHOLDER_RE.match(t.text)]
    leftover_count = len(leftover_tokens)

    # Se ci sono ancora [N] nell'output, mappiamo dove compaiono rispetto ai token parola
    out_words_before_tok = [0] * (len(out_tokens) + 1)
    for idx, t in enumerate(out_tokens):
        out_words_before_tok[idx + 1] = out_words_before_tok[idx] + (1 if t.is_word else 0)

    leftover_wpos_and_n: list[tuple[int, int]] = []
    for idx, t in enumerate(out_tokens):
        m = _PLACEHOLDER_RE.match(t.text)
        if m:
            leftover_wpos_and_n.append((out_words_before_tok[idx], int(m.group(1))))

    # Mappa approssimata skel_wpos -> out_wpos per escludere subito i gap rimasti [N]
    skel_to_out_wpos: dict[int, int] = {0: 0, len(skel_words): len(out_words)}
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for off in range(i2 - i1 + 1):
                skel_to_out_wpos[i1 + off] = j1 + off

    untouched_gap_indices: set[int] = set()
    if strategy == "B" and leftover_wpos_and_n:
        used_leftovers: set[int] = set()
        for g_idx, w_pos in enumerate(gap_wpos):
            expected_n = int(manifest[g_idx]["n_removed"])
            # Trova la posizione stimata in out_words
            nearest_skel = min(skel_to_out_wpos.keys(), key=lambda k: abs(k - w_pos))
            est_out_wpos = skel_to_out_wpos[nearest_skel] + (w_pos - nearest_skel)
            for l_idx, (l_wpos, l_n) in enumerate(leftover_wpos_and_n):
                if l_idx not in used_leftovers and l_n == expected_n and abs(l_wpos - est_out_wpos) <= 3:
                    untouched_gap_indices.add(g_idx)
                    used_leftovers.add(l_idx)
                    break

    insert_at = {
        i1: idx for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes) if tag == "insert"
    }
    replaces = [
        (i1, i2, idx)
        for idx, (tag, i1, i2, j1, j2) in enumerate(opcodes)
        if tag == "replace"
    ]

    op_to_gaps: dict[int, list[int]] = {}
    for g_idx, w_pos in enumerate(gap_wpos):
        if g_idx in untouched_gap_indices:
            continue

        if w_pos in insert_at:
            op_to_gaps.setdefault(insert_at[w_pos], []).append(g_idx)
            continue

        best_op = None
        best_dist = None
        for r_i1, r_i2, op_idx in replaces:
            if r_i1 <= w_pos <= r_i2:
                best_op = op_idx
                best_dist = 0
                break
            dist = min(abs(w_pos - r_i1), abs(w_pos - r_i2))
            if dist <= 3 and (best_dist is None or dist < best_dist):
                best_op = op_idx
                best_dist = dist

        if best_op is not None:
            op_to_gaps.setdefault(best_op, []).append(g_idx)

    inferred_by_gap: list[list[str]] = [[] for _ in manifest]

    for op_idx, g_indices in op_to_gaps.items():
        tag, i1, i2, j1, j2 = opcodes[op_idx]
        if tag == "insert":
            new_words = [w for w in out_words[j1:j2] if not _PLACEHOLDER_RE.match(w)]
        else:
            new_words = _extract_replace_new_words(skel_words[i1:i2], out_words[j1:j2])

        if len(g_indices) == 1:
            inferred_by_gap[g_indices[0]] = new_words
        elif new_words:
            cursor = 0
            for k, g_idx in enumerate(g_indices):
                n_exp = max(1, int(manifest[g_idx]["n_removed"]))
                remaining_words = len(new_words) - cursor
                if remaining_words <= 0:
                    break
                if k == len(g_indices) - 1:
                    inferred_by_gap[g_idx] = new_words[cursor:]
                else:
                    take = min(n_exp, remaining_words)
                    inferred_by_gap[g_idx] = new_words[cursor : cursor + take]
                    cursor += take

    corrections: list[dict] = []
    for g_idx, (entry, inf) in enumerate(zip(manifest, inferred_by_gap)):
        n = entry["n_removed"]
        if len(inf) == 0:
            status = "not_filled"
        elif len(inf) == n:
            status = "filled"
        else:
            status = "wrong_length"
        corrections.append(
            {
                "gap_id": entry["gap_id"],
                "inferred": inf,
                "status": status,
                "leftover_placeholder": g_idx in untouched_gap_indices,
                "leftover_placeholders_count": leftover_count,
            }
        )
    return corrections


def load_manifest_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]

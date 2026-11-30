"""Prompt compatto per Strategia B (segnaposto [N]) ottimizzato per velocità e riempimento."""

COMPRESS_B_TEMPLATE = (
    "Riscrivi il testo italiano sostituendo OGNI segnaposto [N] con esattamente N parole "
    "([1]=1 parola, [2]=2 parole, [3]=3 parole). Rimuovi tutte le parentesi [ e ]. "
    "Copia identiche tutte le altre parole.\n"
    "Esempio:\n"
    "Input: Il treno [2] in stazione [1] dieci [3].\n"
    "Output: Il treno è arrivato in stazione dopo dieci minuti di ritardo.\n\n"
    "Testo:\n{skeleton}"
)

DECOMPRESS_B_TEMPLATE = (
    "Ricostruisci il testo italiano sostituendo OGNI segnaposto [N] con esattamente N parole "
    "([1]=1 parola, [2]=2 parole, [3]=3 parole). Rimuovi tutte le parentesi [ e ]. "
    "Copia identiche tutte le altre parole.\n"
    "Esempio:\n"
    "Input: Il treno [2] in stazione [1] dieci [3].\n"
    "Output: Il treno è arrivato in stazione dopo dieci minuti di ritardo.\n\n"
    "Testo:\n{skeleton}"
)

RETRY_B_TEMPLATE = (
    "Nel testo seguente sono rimasti dei segnaposto [N] non sostituiti. "
    "Sostituisci OGNI [N] con N parole italiane sensate ([1]=1 parola, [2]=2 parole, [3]=3 parole) "
    "eliminando [ e ]. Lascia invariato tutto il resto.\n\n"
    "{skeleton}"
)


def build_prompt(
    strategy: str,
    skeleton: str,
    mode: str = "compress",
    error_gap_ids: list[int] | None = None,
) -> str:
    if strategy != "B":
        raise ValueError(f"Strategia non supportata: {strategy!r}")

    if mode == "compress":
        return COMPRESS_B_TEMPLATE.format(skeleton=skeleton)

    if mode == "decompress":
        _ = error_gap_ids
        return DECOMPRESS_B_TEMPLATE.format(skeleton=skeleton)

    if mode == "retry":
        return RETRY_B_TEMPLATE.format(skeleton=skeleton)

    raise ValueError(f"Modalità non supportata: {mode!r}")

from __future__ import annotations

import json

from spell_corrector import SpellCorrector, damerau_levenshtein
from spell_corrector.cli import main


def test_damerau_levenshtein_operations() -> None:
    # Exact match, substitution, deletion, insertion, and adjacent transposition
    assert damerau_levenshtein("protocol", "protocol") == 0
    assert damerau_levenshtein("speling", "spelling") == 1  # insertion
    assert damerau_levenshtein("recieve", "receive") == 1  # adjacent transposition
    assert damerau_levenshtein("inconvient", "inconvenient") == 2  # 2 deletions


def test_norvig_benchmark_single_and_double_edit_typos() -> None:
    engine = SpellCorrector()
    cases = {
        "speling": "spelling",
        "korrectud": "corrected",
        "bycycle": "bycycle",  # out-of-vocab word stays untouched
        "inconvient": "inconvenient",
        "arrainged": "arranged",
        "peotry": "poetry",
        "peotryy": "poetry",
        "word": "word",
        "accomodate": "accommodate",
        "seperate": "separate",
        "definately": "definitely",
        "occurence": "occurrence",
        "arquitecture": "architecture",
        "distributd": "distributed",
    }
    for typo, expected in cases.items():
        res = engine.correct_word(typo)
        assert res.corrected == expected, f"{typo} -> {res.corrected}"


def test_case_preservation_acronym_guard_and_document_stream() -> None:
    engine = SpellCorrector()

    # Title-Case and ALL-CAPS preservation
    assert engine.correct_word("Speling").corrected == "Spelling"
    assert engine.correct_word("ARCHITCTURE").corrected == "ARCHITECTURE"

    # Short technical acronyms (TCP, DNS, SQL) are protected from false correction
    assert engine.correct_word("TCP").corrected == "TCP"
    assert engine.correct_word("SQL").corrected == "SQL"

    # Full sentence stream preserves punctuation, numbers, and spacing
    raw = "Thier distributd systms guarentee 99.9% latncy performnce!"
    fixed = engine.correct_text(raw)
    assert fixed == "Their distributed systems guarantee 99.9% latency performance!"


def test_custom_corpus_training_and_cli_json_roundtrip(capsys) -> None:
    engine = SpellCorrector(use_default_corpus=True)
    trained_count = engine.train_from_text(
        "bitcask bitcask bitcask memtable wal compaction"
    )
    assert trained_count == 6
    assert engine.correct_word("bitcsk").corrected == "bitcask"
    assert engine.correct_word("memtabl").corrected == "memtable"

    rc = main(["suggest", "speling", "--top-k", "3", "--json"])
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["corrected"] == "spelling"
    assert payload["edit_distance"] == 1
    assert len(payload["candidates"]) >= 1

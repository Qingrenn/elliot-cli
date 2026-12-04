"""TimeSage-EV (easy tier): single-turn generation scored by answer matching.

Covers only upstream's deterministic keypoint-accuracy axis. Task contracts
and the pinned instance ids come from ``contracts.json``, built from upstream's
``evbench/tasks/`` at the commit it records.

The CSV comes first in the prompt so that a model whose context is too short
loses the oldest rows to lm-eval's left truncation, not the instructions.
"""

import json
import os
import re

with open(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "contracts.json")
) as contracts_file:
    _CONTRACTS = json.load(contracts_file)
SCENARIOS: dict = _CONTRACTS["scenarios"]
_INSTANCE_IDS = frozenset(_CONTRACTS["instance_ids"])

_BRIEF_CSV_PHRASE = "`timeseries.csv` in your working directory"
_BRIEF_CSV_REPLACEMENT = "`timeseries.csv` (shown in full under # Data above)"
_THINK_END = "</think>"
_ANSWER_LINE = re.compile(r"ANSWER\s*:\s*(.+)", re.IGNORECASE)
_STRIP_CHARS = " \t\r\n`'\"*_.,;:!()[]<>"
# "La Niña" must match the option "La Nina".
_ACCENT_FOLD = str.maketrans("ñÑ", "nN")
# Hyphens count as word characters so "Neutral" never matches inside "ENSO-Neutral".
_TOKEN_START = r"(?<![\w-])"
_TOKEN_END = r"(?![\w-])"


# --- Dataset ----------------------------------------------------------------
def process_docs(dataset):
    # The HF dataset is live and gains periods; evaluate only the pinned ones.
    return dataset.filter(lambda doc: doc["id"] in _INSTANCE_IDS)


# --- Prompt -----------------------------------------------------------------
def doc_to_text(doc: dict) -> str:
    contract = SCENARIOS[doc["scenario_id"]]
    brief = contract["session_brief"].replace(_BRIEF_CSV_PHRASE, _BRIEF_CSV_REPLACEMENT)
    csv = doc["timeseries"].rstrip("\n")
    options = " / ".join(f"`{option}`" for option in contract["options"])
    return (
        "# Data\n\n"
        "Contents of `timeseries.csv`:\n\n"
        f"```csv\n{csv}\n```\n\n"
        f"{brief}\n\n"
        "# Question\n\n"
        f"{doc['question'].strip()}\n\n"
        "# Answer Format\n\n"
        "Answer Q1 only; skip the Q2 summary. You may reason briefly, then end "
        "your reply with one final line of exactly this form:\n"
        "ANSWER: <option>\n"
        f"where <option> is one of: {options}\n"
    )


def doc_to_target(doc: dict) -> str:
    contract = SCENARIOS[doc["scenario_id"]]
    gold = json.loads(doc["ground_truth"])[contract["answer_field"]]
    canonical = _canonical(gold, contract["options"])
    if canonical is None:
        raise ValueError(
            f"{doc['id']}: gold {gold!r} is not one of {contract['options']}"
        )
    return canonical


# --- Answer matching ----------------------------------------------------------
def _normalize(text: str) -> str:
    text = text.translate(_ACCENT_FOLD).strip(_STRIP_CHARS)
    return re.sub(r"\s+", " ", text).lower()


def _canonical(value, options: list[str]) -> str | None:
    """Map a raw value (string or JSON scalar) to its canonical option."""
    if isinstance(value, bool):
        value = "true" if value else "false"
    if not isinstance(value, str):
        return None
    by_normalized = {_normalize(option): option for option in options}
    return by_normalized.get(_normalize(value))


def _last_mentioned(text: str, options: list[str]) -> str | None:
    """The option mentioned last as a whole token; on a tie, the longer option."""
    text = text.translate(_ACCENT_FOLD)
    candidates = []
    for option in options:
        pattern = _TOKEN_START + re.escape(option).replace(r"\ ", r"\s+") + _TOKEN_END
        starts = [match.start() for match in re.finditer(pattern, text, re.IGNORECASE)]
        if starts:
            candidates.append((starts[-1], len(option), option))
    return max(candidates)[2] if candidates else None


def extract_answer(text: str, options: list[str]) -> str | None:
    """The model's answer as a canonical option, or None if absent.

    Ignores reasoning before the last ``</think>``. Uses the last ``ANSWER:``
    line that names an option, because rambling completions often add a later
    ``ANSWER: <summary>`` line. With no ``ANSWER:`` line, falls back to the
    option mentioned last.
    """
    if _THINK_END in text:
        text = text.rsplit(_THINK_END, 1)[1]
    answer_lines = _ANSWER_LINE.findall(text)
    if not answer_lines:
        return _last_mentioned(text, options)
    for line in reversed(answer_lines):
        found = _canonical(line, options) or _last_mentioned(line, options)
        if found:
            return found
    return None


def process_results(doc: dict, results: list[str]) -> dict[str, int]:
    # Upstream _match_enum / _match_boolean: exact equality with the gold
    # value, after mapping both sides to the canonical option spelling.
    contract = SCENARIOS[doc["scenario_id"]]
    prediction = extract_answer(results[0], contract["options"])
    return {
        "exact_match": int(prediction is not None and prediction == doc_to_target(doc))
    }

"""
Utility functions for the ADR detection pipeline.

Provides binary classification of LLM JSON responses (ADR present / absent).
"""

import ast
import json

import pandas as pd

# Keys that carry commentary rather than ADR records, so an object holding
# nothing but these is still an empty result.
_META_KEYS = ("reason", "reasons", "explanation", "note", "notes", "_failed")

# Matched as SUBSTRINGS: a model that means "no ADR" often wraps or buries the
# sentinel instead of emitting the clean {"result": "No Side Effect"}.
_FAILURE_MARKERS = ("No Side Effect", "Parsing Error", "LLM call or JSON")


# "Error" is too common a word to match as a substring, so the lost-call
# sentinel is tested against the parsed `result` field only.
def _is_lost_call(obj):
    """True for the sentinel run_adr_detection writes on an exception."""
    return (isinstance(obj, dict)
            and isinstance(obj.get("result"), str)
            and obj["result"].strip().lower() == "error")


def _is_empty_payload(obj):
    """True when a parsed response carries no ADR record.

    `{"results": []}` is the case that matters: a negative answer that a plain
    "does the dict have keys" test scores as an ADR. Models split on which empty
    form they emit, so without this a formatting difference becomes a
    specificity difference.
    """
    if obj is None:
        return True

    if isinstance(obj, (list, tuple, set)):
        return len(obj) == 0

    if isinstance(obj, dict):
        if obj.get("_failed"):
            return True
        payload = {k: v for k, v in obj.items() if k not in _META_KEYS}
        if not payload:
            return True
        # Every record slot empty.
        return all(
            v is None or (isinstance(v, (str, list, tuple, set, dict))
                          and len(v) == 0)
            for v in payload.values()
        )

    return str(obj).strip() == ""


def _parse_maybe(s):
    """Best-effort decode of a JSON / Python-literal string."""
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(s)
        except Exception:
            continue
    return None


def classify_certainty(x):
    """Convert a side_effect column value to binary: 0 (no ADR) or 1 (ADR present)."""

    # 1. Already a Python container (in-memory pipeline output).
    if isinstance(x, (list, dict)):
        if _is_empty_payload(x) or _is_lost_call(x):
            return 0
        if any(m in str(x) for m in _FAILURE_MARKERS):
            return 0
        return 1

    # 2. Missing / blank.
    try:
        if pd.isna(x):
            return 0
    except (TypeError, ValueError):
        pass

    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return 0

    if any(m in s for m in _FAILURE_MARKERS):
        return 0

    # 3. String form of a list/dict (as re-read from Excel).
    parsed = _parse_maybe(s)
    if isinstance(parsed, (list, dict)):
        if _is_empty_payload(parsed) or _is_lost_call(parsed):
            return 0
        return 1

    # 4. Non-empty text with no failure marker -> treat as ADR present.
    return 1

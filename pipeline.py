"""
ADR Detection Pipeline — unified runner for shorthand and narrative clinical notes.

Three passes over each note, each ending with the same final ADR agent, so the
three output columns can be compared directly:

    Step 1  medications → ADR candidates → ADR agent    (de novo)
    Step 2  + alternative-cause check      → ADR agent
    Step 3  + validation of that check     → ADR agent  (the reported result)

Usage:
    # Shorthand style
    python pipeline.py data.xlsx --style shorthand --note-col note_preprocessed

    # Narrative style (e.g., MIMIC discharge summaries)
    python pipeline.py data.xlsx --style narrative --note-col text

Options:
    --style       shorthand | narrative  (default: shorthand)
    --note-col    Column name containing the clinical note text
    --model       OpenRouter model name  (default: google/gemini-3-flash-preview)
    --limit       Process only the first N rows (smoke test)
    --final-only  Call the ADR agent once, after Step 3, and skip its two
                  intermediate runs. The final result is produced from the same
                  inputs either way: the intermediate runs feed nothing forward
                  and exist to report per-step performance. Used by the
                  dashboard; saves two LLM calls per note.

Output:
    <input>_results.xlsx — each agent's output, the three *_side_effect columns
    with their _binary scores, and `failed_steps`: the agent calls lost for that
    row. A row with a non-empty `failed_steps` is missing data, not a negative
    finding, which is why the evaluation also prints a report excluding them.
    An evaluation report needs a `label` column; without one it is skipped and
    the results are saved just the same.

Requires OPENROUTER_API_KEY in the environment or a .env file.
"""

import argparse
import json
import os
import time
import warnings

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None

from agents import (
    BaseAgent, PARSE_RETRIES, REPAIR, TEMPERATURE_AGENTS,
    Context_Agent, Medications_Agent, ADRcandidates_Agent,
    AlternativeCauseCheck_Agent, AlternativeCauseValidation_Agent, ADR_Agent,
)
from utils import classify_certainty

load_dotenv()


# ============================================================================
# Row-level helpers
# ============================================================================
def is_missing(obj):
    """True when *obj* carries no value at all.

    `pd.isna` returns an ARRAY for a list-like and `not array` raises
    "truth value ... is ambiguous", so every missing-value test goes here.
    """
    if obj is None:
        return True
    if isinstance(obj, (list, dict, tuple, set, str)):
        return len(obj) == 0
    try:
        result = pd.isna(obj)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, bool) else False


# ============================================================================
# Evaluation
# ============================================================================
def evaluate_performance(df, pred_col, label_col="label"):
    """Score *pred_col* against *label_col* and print the confusion matrix.

    `label == 2` ("possible") is folded into 0, matching how the datasets were
    annotated. With no label column this only writes the binary column.
    """
    binary_col = f"{pred_col}_binary"
    df[binary_col] = df[pred_col].apply(classify_certainty)

    if label_col not in df.columns:
        print(f"[Info] '{label_col}' column not found. Skipping evaluation.")
        return df

    gt = df[label_col].replace(2, 0)
    pred = df[binary_col]
    tp = int(((gt == 1) & (pred == 1)).sum())
    fn = int(((gt == 1) & (pred == 0)).sum())
    fp = int(((gt == 0) & (pred == 1)).sum())
    tn = int(((gt == 0) & (pred == 0)).sum())

    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = (2 * recall * precision / (recall + precision)
          if recall + precision else 0.0)

    print(f"\n----- Evaluation Report for [{pred_col}] -----")
    print(f"  mismatched (label != result): {int((gt != pred).sum())}")
    print(f"  True Positives  (1->1): {tp}")
    print(f"  False Negatives (1->0): {fn}")
    print(f"  False Positives (0->1): {fp}")
    print(f"  True Negatives  (0->0): {tn}")
    print(f"  recall = {recall * 100:.2f}   "
          f"precision = {precision * 100:.2f}   f1 = {f1 * 100:.2f}")
    print(f"  (TP+FN = {tp + fn}, FP+TN = {fp + tn})")
    print("-" * 50)
    return df


def evaluate_excluding_failures(df, pred_col, label_col="label"):
    """The same report over the rows whose agent calls all succeeded.

    A row listed in `failed_steps` has missing data, not a negative finding.
    Scoring it as 0 understates recall, so both numbers are printed rather than
    silently picking one.
    """
    if "failed_steps" not in df.columns:
        return df

    clean = df[df["failed_steps"].fillna("") == ""]
    n_dropped = len(df) - len(clean)
    if n_dropped == 0:
        return df

    print(f"\n[!] Below excludes the {n_dropped} row(s) that lost an agent "
          f"call — scoring them as 0 understates recall.")
    evaluate_performance(clean.reset_index(drop=True), pred_col, label_col)
    return df


# ============================================================================
# ADR Detection Helper
# ============================================================================
def run_adr_detection(df, input_info_col, output_col, agent,
                      note_col, style, failed_rows):
    """Iterate over the DataFrame, call the ADR agent, and store results.

    Before any alternative-cause step *input_info_col* is None and the agent is
    handed "" — an empty string, which selects its Independent Extraction
    branch. Afterwards it receives that column serialized to a string.

    Every note reaches the agent, including one whose candidate list came back
    empty: see the note at the call below.
    """
    print(f"\n>>> Detecting Side Effects... "
          f"(Using info: {input_info_col or 'None'})")

    results = []

    for i in tqdm(range(len(df)), desc=f"Writing to {output_col}"):
        try:
            note = df[note_col][i]
            candidates = df["ADR_candidates"][i]

            validation_info = ""
            if input_info_col:
                val_data = df[input_info_col][i]
                if not is_missing(val_data):
                    if isinstance(val_data, (list, dict)):
                        validation_info = json.dumps(val_data, ensure_ascii=False)
                    else:
                        validation_info = str(val_data)

            context = df["context_note"][i] if style == "shorthand" else None

            # A note whose candidate list came back empty is NOT short-circuited
            # to "No Side Effect" here. It goes to the agent, which reads the raw
            # note itself through its Independent Extraction branch.
            response_obj = agent.prompt(
                str(candidates), validation_info, note, context=context,
            )
            if agent.last_failed:
                failed_rows[i].add(output_col)

            results.append(json.dumps(response_obj, ensure_ascii=False))

        except Exception as e:
            print(f"[{i}] Error: {e}")
            failed_rows[i].add(output_col)
            results.append(json.dumps({"result": "Error", "msg": str(e)},
                                      ensure_ascii=False))

    df[output_col] = results
    return df


# ============================================================================
# Main Pipeline
# ============================================================================
def process_pipeline(filename, style, note_col, model, limit=None,
                     final_only=False):
    base_name, ext = os.path.splitext(filename)
    df = pd.read_excel(filename)
    if limit:
        df = df.head(limit).copy()
        print(f"[Info] --limit {limit}: processing the first {len(df)} rows only.")
    start_time = time.time()

    failed_rows = [set() for _ in range(len(df))]

    agent_kwargs = dict(model=model, note_style=style)
    drug_agent = Medications_Agent(**agent_kwargs)
    candidate_agent = ADRcandidates_Agent(**agent_kwargs)
    altcause_agent = AlternativeCauseCheck_Agent(**agent_kwargs)
    validation_agent = AlternativeCauseValidation_Agent(**agent_kwargs)
    adr_agent = ADR_Agent(**agent_kwargs)
    context_agent = Context_Agent(**agent_kwargs) if style == "shorthand" else None

    init_cols = ["medications", "ADR_candidates", "alternative_causes"]
    if style == "shorthand":
        init_cols.insert(0, "context_note")
    for col in init_cols:
        df[col] = None
        df[col] = df[col].astype(object)

    # Printed so a log says what produced it.
    print(f"\n{model} | style={style} | note_col={note_col} | rows={len(df)}")
    print("  temperature = per agent " + ", ".join(
        f"{k}={v}" for k, v in TEMPERATURE_AGENTS.items()))
    print(f"  recovery    = local tiers"
          f"{' + repair call' if REPAIR else ''}"
          f"{f' + {PARSE_RETRIES} full retries' if PARSE_RETRIES else ''}")
    print("  provider    = auto (zdr + data_collection=deny, allow_fallbacks)")
    print("  >> skip_empty = False   json_mode = True")
    if final_only:
        print("  >> final_only = True    (ADR agent runs once, after Step 3; "
              "no per-step columns)")

    # ==================================================================
    # STEP 1: Initial Extraction & De-Novo Detection
    # ==================================================================
    print("\n" + "=" * 70)
    print("[STEP 1] Initial Extraction & Detection")
    print("=" * 70)

    for i in tqdm(range(len(df)), desc="Step 1 Extraction"):
        try:
            note = df[note_col][i]
            if style == "shorthand":
                df.at[i, "context_note"] = context_agent.prompt(note)
                if context_agent.last_failed:
                    failed_rows[i].add("context_note")

            meds = drug_agent.prompt(note)
            df.at[i, "medications"] = meds
            if drug_agent.last_failed:
                failed_rows[i].add("medications")

            context = df["context_note"][i] if style == "shorthand" else None
            cands = candidate_agent.prompt(meds, note, context=context)
            df.at[i, "ADR_candidates"] = cands
            if candidate_agent.last_failed:
                failed_rows[i].add("ADR_candidates")
        except Exception as e:
            print(f"[Step 1][{i}] Error: {e}")
            failed_rows[i].add("step1")
            if style == "shorthand" and is_missing(df.at[i, "context_note"]):
                df.at[i, "context_note"] = ""
            df.at[i, "medications"] = {"medications": []}
            df.at[i, "ADR_candidates"] = {"adr_candidates": []}

    # The ADR agent's Step 1 and Step 2 runs are reporting-only: no later step
    # reads their output. --final-only skips them.
    if not final_only:
        df = run_adr_detection(df, None, "adr_candidates_side_effect",
                               adr_agent, note_col, style, failed_rows)
        df["adr_candidates_side_effect_binary"] = (
            df["adr_candidates_side_effect"].apply(classify_certainty))
    print("Step 1 complete.")

    # ==================================================================
    # STEP 2: Alternative-Cause Check & Detection
    # ==================================================================
    print("\n" + "=" * 70)
    print("[STEP 2] Alternative-Cause Check & Detection")
    print("=" * 70)

    for i in tqdm(range(len(df)), desc="Step 2 Extraction"):
        try:
            context = df["context_note"][i] if style == "shorthand" else None
            conf = altcause_agent.prompt(
                df["ADR_candidates"][i], df[note_col][i], context=context)
            df.at[i, "alternative_causes"] = conf
            if altcause_agent.last_failed:
                failed_rows[i].add("alternative_causes")
        except Exception as e:
            print(f"[Step 2][{i}] Error: {e}")
            failed_rows[i].add("alternative_causes")
            df.at[i, "alternative_causes"] = {"results": []}

    if not final_only:
        df = run_adr_detection(df, "alternative_causes", "alternative_cause_side_effect",
                               adr_agent, note_col, style, failed_rows)
        df["alternative_cause_side_effect_binary"] = (
            df["alternative_cause_side_effect"].apply(classify_certainty))
    print("Step 2 complete.")

    # ==================================================================
    # STEP 3: Validation & Final Detection
    # ==================================================================
    print("\n" + "=" * 70)
    print("[STEP 3] Validation Check & Final Detection")
    print("=" * 70)

    df["alternative_cause_validation"] = None
    df["alternative_cause_validation"] = df["alternative_cause_validation"].astype(object)

    for i in tqdm(range(len(df)), desc="Step 3 Extraction"):
        try:
            context = df["context_note"][i] if style == "shorthand" else None
            val = validation_agent.ver1_prompt(
                df[note_col][i], df["alternative_causes"][i], context=context)
            df.at[i, "alternative_cause_validation"] = val
            if validation_agent.last_failed:
                failed_rows[i].add("alternative_cause_validation")
        except Exception as e:
            print(f"[Step 3][{i}] Error: {e}")
            failed_rows[i].add("alternative_cause_validation")
            df.at[i, "alternative_cause_validation"] = {"validation_questions": []}

    df = run_adr_detection(df, "alternative_cause_validation", "validation_side_effect",
                           adr_agent, note_col, style, failed_rows)
    df["validation_side_effect_binary"] = (
        df["validation_side_effect"].apply(classify_certainty))

    # Audit: which calls were lost per row. A lost call is missing data, so it
    # must not be scored as a negative.
    df["failed_steps"] = [",".join(sorted(f)) for f in failed_rows]
    n_failed = sum(1 for f in failed_rows if f)
    if n_failed:
        print(f"\n[Audit] {n_failed}/{len(df)} row(s) lost at least one agent "
              f"call — see `failed_steps`.")
        per_step = {}
        for f in failed_rows:
            for step in f:
                per_step[step] = per_step.get(step, 0) + 1
        for step, n in sorted(per_step.items(), key=lambda kv: -kv[1]):
            print(f"[Audit]   {step}: {n}")
    else:
        print("\n[Audit] every agent call was answered.")

    # `{base}_results{ext}`, which is the path dashboard/app.py looks for after
    # it runs this script. Do not add a configuration tag here without updating
    # the dashboard to match.
    output_file = f"{base_name}_results{ext}"
    df.to_excel(output_file, index=False)
    print(f"Saved: {output_file}")

    BaseAgent.report_stats()

    eval_cols = (("validation_side_effect",) if final_only else
                 ("adr_candidates_side_effect", "alternative_cause_side_effect",
                  "validation_side_effect"))
    for col in eval_cols:
        evaluate_performance(df, col, label_col="label")
        evaluate_excluding_failures(df, col, label_col="label")

    print(f"\nCompleted. Total time: {(time.time() - start_time) / 60:.1f} min")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Run the multi-agent ADR detection pipeline over "
                    "OpenRouter.")
    parser.add_argument("filename", type=str, help="Input Excel file")
    parser.add_argument("--style", choices=["shorthand", "narrative"],
                        default="shorthand",
                        help="shorthand = abbreviated records (a Context agent "
                             "expands them first); narrative = full-sentence "
                             "notes, which skip that step")
    parser.add_argument("--note-col", type=str, default=None,
                        help="Column holding the note text. Default: "
                             "note_preprocessed (shorthand) / text (narrative)")
    parser.add_argument("--model", type=str,
                        default="google/gemini-3-flash-preview",
                        help="OpenRouter model id")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N rows (smoke test)")
    parser.add_argument("--final-only", action="store_true",
                        help="Call the ADR agent only after Step 3 and skip "
                             "its Step 1 and Step 2 runs, which feed nothing "
                             "forward. Same final result, two fewer LLM calls "
                             "per note, no per-step columns")
    args = parser.parse_args()

    if not os.path.exists(args.filename):
        print(f"Error: File not found - {args.filename}")
        return

    # Without this the OpenAI SDK raises about OPENAI_API_KEY, which is not the
    # variable this pipeline uses and sends people looking in the wrong place.
    if not os.getenv("OPENROUTER_API_KEY"):
        print("Error: OPENROUTER_API_KEY is not set. Put it in a .env file "
              "next to this script (see .env.example) or export it.")
        return

    note_col = args.note_col or (
        "note_preprocessed" if args.style == "shorthand" else "text")

    process_pipeline(args.filename, args.style, note_col, args.model,
                     limit=args.limit, final_only=args.final_only)


if __name__ == "__main__":
    main()

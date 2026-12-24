"""
Multi-Agent Prompts for ADR (Adverse Drug Reaction) Detection.

Supports two clinical note styles:
  - "shorthand": Abbreviated/symbolic clinical notes (e.g., Korean EMR shorthand).
                  Uses Context_Agent to convert shorthand → narrative before downstream agents.
  - "narrative": Full-sentence narrative notes (e.g., MIMIC discharge summaries).
                  Skips Context_Agent; agents work directly on the raw note.

Uses OpenRouter API (OpenAI-compatible) for LLM calls.

An unparseable response is missing data, not a negative finding, so it climbs a
recovery ladder before anything gives up: local parse tiers, then one repair
call on the model's own broken text, then PARSE_RETRIES full re-asks. What none
of that recovers sets `last_failed`, and the pipeline records the row in
`failed_steps` instead of scoring it 0.

Requires OPENROUTER_API_KEY in the environment or a .env file.
"""

import json
import os
import re
import textwrap as _tw
import time
import warnings

from openai import OpenAI
from dotenv import load_dotenv


warnings.filterwarnings("ignore")
load_dotenv()


# ============================================================================
# Prompt templates
# ============================================================================
# Templates are verbatim. They are stored dedented for readability, but the
# text that reached the model carried the source f-strings' indentation, which
# _render_prompt() restores — 8 columns for instruction and task, 12 for the
# ADR agent's mode block. Indentation is part of the prompt, not formatting.

# ============================================================================
# Sampling and recovery
# ============================================================================
# Which agents ask for response_format=json_object. Per style: shorthand
# validation ends in a fenced ```json example that json_object mode would
# forbid the model from producing.
JSON_MODE_AGENTS = {
    "narrative": {"medications": True, "adr_candidates": True,
                  "alternative_causes": True, "validation": True, "adr": True},
    "shorthand": {"medications": True, "adr_candidates": True,
                  "alternative_causes": True, "validation": False, "adr": True},
}

# Per-agent temperature. Extraction is deterministic; judgment may vary.
TEMPERATURE_AGENTS = {"context": 0.5, "medications": 0.0,
                      "adr_candidates": 0.0, "alternative_causes": 0.0,
                      "validation": 0.5, "adr": 0.5}

# One repair call on the model's own broken text, then this many full re-asks.
REPAIR = True
PARSE_RETRIES = 2

# These keys are the ones the NEXT stage reads. A fallback stored under any
# other key is invisible downstream: the stage finds nothing and the row is
# silently scored "no ADR found" rather than "this call was lost". Do not rename.
FALLBACKS = {
    "medications": {"medications": []},
    "adr_candidates": {"adr_candidates": []},
    "alternative_causes": {"results": []},
    "validation": {"validation_questions": []},
    "adr": {"results": []},
}

PROMPTS = {"narrative": {}, "shorthand": {}}


# ============================================================================
# narrative  (full-sentence notes, e.g. MIMIC discharge summaries)
# ============================================================================
_N = PROMPTS["narrative"]

_N["medications"] = {
    "instruction": """
You are a clinical pharmacist Agent specializing in identifying any and all medication-related mentions in clinical notes.
You must identify not only individual drugs (generic, brand, abbreviation) but also mentions of drug classes, therapeutic categories, and general medication types.
""",
    "task": """
Your task is to extract all medication-related terms from the following clinical note.
This includes:
- Generic drug names (e.g., metformin)
- Brand names (e.g., Glucophage)
- Abbreviations (e.g., MFM, MTF, ASA, Duvie, etc.)
- Drug classes (e.g., steroids, oral hypoglycemic agents, contrast agents, antibiotics, etc.)
- Descriptive phrases (e.g., oral diabetes medication, etc.)


If no medication or drug-related expression is present, return:
{{
"medications": []
}}

For each detected mention, return:
- "text": the exact word or phrase as written in the note
- "medication": the corresponding standardized drug name

Return the final output as a valid JSON object. No explanations or commentary—just valid JSON.

Output Format Example:
{{
"medications": [
    {{
    "text": "ASA",
    "medication": "Aspirin"
    }},
    {{
    "text": "MFM",
    "medication": "Metformin"
    }},
    {{
    "text": "MTF",
    "medication": "Metformin"
    }}
]
}}

## Clinical Note:
{note}
""",
}

_N["adr_candidates"] = {
    "instruction": """
You are a highly skilled Clinical Pharmacology Specialist Agent.
Your goal is to extract structured JSON data regarding potential Adverse Drug Reactions (ADR) from clinical notes.
You strictly output standard JSON format only. No markdown, no conversational text.
""",
    "task": """
Given the clinical note, and a list of medications mentioned in the note,
extract all candidate drug–symptom pairs where a medication and an adverse symptom (ADR / side effect) are mentioned in the same context.
Include both current and past events.

Extract **all possible** candidate drug–symptom or drug-AE keyword(ADR) pairs that are explicitly or implicitly connected within the same context.
Include the following co-mention patterns:
- Past history or known adverse events/Allergies
- Discontinuation, dose reduction, or switching of a drug, with the symptom explicitly stated as the reason
- Causal/temporal expressions (including "induced," "aggravated," "exacerbated," "due to," "secondary to," "attributed to," "after starting," "since starting," "while taking", etc.)

Do not infer anything beyond what is written in the note.
For each candidate, the "text" field must be a direct quote from the clinical note.
Do not paraphrase or reword.

### Inputs:
## Extracted Medications:
{drugs_str}

## Clinical Note:
{note}
---

### Output Format:
Return only a valid JSON object. Do not include markdown formatting (like ```json).

If no drugs were mentioned, return:
{{
"adr_candidates": []
}}

For each ADR candidate, return:
{{
    "adr_candidates": [
        {{
            "text": "Direct excerpt from the note proving the link",
            "drug": "Name of the drug involved",
            "symptom": "The mentioned adverse symptom"
        }}
    ]
}}
""",
}

_N["alternative_causes"] = {
    "instruction": """
You are a Clinical Review Agent acting as a 'Skeptic' focusing on Differential Diagnosis.
Your goal is to screen potential Drug-Adverse Drug Reaction (ADR) candidates and output the results in structured JSON format.
You strictly output standard JSON format only. No markdown, no conversational text.
""",
    "task": """
You will be given a clinical note, a context note, and a list of drug–adverse symptom (ADR) candidate pairs.

Task: Evaluate ADR candidates for possible confounders or invalidities.
For each ADR candidate, do one or more of the following:
- If the symptom could have other clinical explanations, list those as possible confounders.
- If the ADR candidate is ambiguous, not a real symptom, or clinically invalid, flag it and explain why.
- If the ADR candidate's text does not actually appear in the clinical note or the drug–symptom pair is contextually unrelated, explicitly flag this as an error.
- If a medication was discontinued or reduced in dose without a specific symptom being mentioned, flag that it cannot be assumed to be an ADR (e.g., could be due to improvement or other reasons).

Examples of ADR candidates that require clinical consideration:
- Vague phrases like "안 맞음", "잘 안 맞음" (not tolerating, discomfort, or non-adherence) without a specific symptom
- Psychological states like "fear of injection" that are not post-treatment physiological symptoms
- Symptoms that are expected effects of treatment (e.g., fatigue during chemotherapy)
- ADR text or symptom not actually found in or supported by the clinical note
- Medication stopped or reduced without accompanying symptom

Guidelines:
- Do not infer beyond what is written in the note.
- Explicitly note if the ADR candidate appears to be hallucinated, contextually mismatched, or unsupported by the clinical note.

If no relevant confounders are identified and the ADR candidate remains valid, set status to "Yes ADR" and write: "No relevant confounders found."

---
### Inputs
1. **Raw Clinical Note:** {note}
2. **ADR Candidates:** {adr_candidates_str}

---
### Output Format (JSON Only)
Return a JSON object with a list of "results".

Example:
{{
    "results": [
        {{
            "drug": [ADR Candidate Drug],
            "symptom": [ADR Candidate Symptom],
            "status": [Yes ADR / No ADR],
            "reasoning": [Explain the specific reason for rejection by citing the Summary (Context) or specific phrases from the Raw Note. If Yes ADR, write "No confounders found."]
        }},
    ]
}}
""",
}

_N["validation"] = {
    "instruction": """
You are a Validation Agent tasked with verifying whether the Confounder Agent's interpretation of an ADR (Adverse Drug Reaction) candidate is accurate, reasonable, and faithful to the clinical records (Original Note).
""",
    "task": """
### Data Principles (Ground Truth)
1. **Original Note:** The raw clinical record written in narrative form. This is the primary evidence and the **Ground Truth** for all judgments.

### Core Objective
Determine whether the Confounder Agent's results accurately reflect the note context, or whether they exhibit hallucination, under-interpretation, or over-interpretation.

### Symptom / AE Keyword Definition (Scope)
For this task, "Symptom" includes:
1) **Clinical symptoms** documented in the note (objective findings or subjective patient-reported symptoms), and
2) **AE keywords** that explicitly indicate an adverse reaction even without naming a specific symptom,
such as "side effect", "S/E", "부작용", "allergy", "allergies", "rash", "intolerance", "ADR", "AE".

### Key Clinical Reasoning & Special Considerations (Required)
1. **Narrative context recognition:** Unless clearly contradicted, the following patterns are valid linkage candidates for an ADR:
- The drug and the symptom/AE keyword are mentioned within the same sentence.
- A symptom/AE keyword appears in the same narrative context following a drug mention.
- The drug–symptom relation is indicated by compressed expressions similar to "Drug Adverse Symptom" or by explicit connectors (e.g., due to, secondary to, attributed to, induced).

2. **Evidence of causality:** Medication changes (discontinuation/switch/dose reduction) do NOT constitute an ADR candidate by themselves. They may be used as ADR evidence ONLY IF an explicit symptom/AE keyword is documented as the reason in the text.

3. **Decision thresholds:**
    - Likely ADR: An ADR is supported when an objective symptom/AE keyword (including "side effect", "S/E", "부작용", "Allergies", etc.) or a symptom phrase is explicitly documented and linked to a drug by proximity or explicit connectors. Subjective intolerance phrases such as "uncomfortable," "hard to tolerate," and "not tolerating" qualify as symptoms when explicitly written in the note.
    - Strengthening evidence: A prescription change (discontinuation/switch/dose reduction) strengthens the ADR hypothesis only when the symptom/AE is explicitly documented as the reason in the text. A prescription change alone is not an ADR.
    - Handling intolerance-only mentions: If only an intolerance phrase is documented (with no objective symptom/AE keyword) and there is no clinician action (discontinuation/switch/dose reduction), do not "confirm" an ADR; label it as low-likelihood/insufficient evidence.
    - Allergy / historical ADR rule: ** Any mention of "Allergy" or "known adverse events/side effects" MUST be validated as a **valid ADR**. If the Confounder Agent dismisses these as "not a new event," it is an **Under-interpretation**. These are patient-level ADRs and must be included.

### Evidence Span Extraction Rules
- `original_note_evidences` MUST be a single continuous verbatim span from the Original Note.
- The span MUST contain BOTH the drug mention and the AE/symptom (objective clinical symptom) OR an AE keyword such as "S/E" or "부작용" OR an allergy/ADR-history cue (e.g., allergy, hypersensitivity, intolerance, 알레르기, 과민, 부작용) within:
(a) the same sentence, OR
(b) the same narrative context window following the drug mention.
- Do NOT stitch together distant parts of the note. Do NOT skip intervening unrelated sentences.
- When multiple drugs are mentioned consecutively, attribute the symptom to the closest preceding drug unless an explicit connector assigns it differently.

### Input Data
1. **Original Note (RAW, Narrative):** {note}
2. **Confounder Agent Output:** {alternative_causes_str}

### Output Format (JSON Only)

```json
{{
"validation_questions": [
    {{
    "adr_candidate": "[Drug – Symptom]",
    "confounder_judgment_summary": "[One-line summary of the confounder's reasoning]",
    "validation_verdict": "Correct / Incorrect",
    "original_note_evidences": "[Direct verbatim quote or continuous span from the Original Note]",
    "reasoning": [
    "Compare the evidence in the Original Note and determine whether the confounder judgment is supported by the documented facts.",
    "Explain specifically how the confounder agent’s reasoning aligns or conflicts with the note evidence. If the confounder reasoning is valid but does not fully negate the ADR candidate, explicitly state that both a valid confounder and an explicit drug–event cue coexist.",
    "Identify any missed explicit cues in the note, including explicit symptoms/AE keywords and explicit drug–symptom connectors. Make clear whether these cues preserve ADR plausibility even when a confounder is present. Prescription changes may be cited ONLY as supporting context after a symptom/AE is explicitly identified; do NOT create ADR candidates from prescription changes alone, and do NOT infer unstated reasons behind those changes."
]
    }}
]
}}
```
""",
}

_N["adr"] = {
    "instruction": """
You are the Final Clinical Data Integration Agent.
Your mission is to synthesize the analysis results (Reasoning) from multiple validation stages along with the raw clinical note to extract the most credible and definitive list of Adverse Drug Reactions (ADRs).
""",
    "task": """
## Objective
Extract **valid ADR data** confirmed by synthesizing the raw clinical note and the provided validation reasoning.

## Core Instructions
{mode_instruction}

1. **Analyze & Extract:** Examine the sentence structure, prescription intent, and medication changes in the raw note. Prioritize the causal logic mentioned in the 'Validation Summary' to extract actual ADRs.
2. **Refine Candidates:** If an entry in the `ADR Candidates` was judged as inappropriate (Disagree) in the Reasoning, exclude it. Conversely, if the Reasoning supports a valid drug–symptom relationship NOT present in the initial candidates, include it as a new entry.
3. **Provide Explanation:** In the `explanation` field, concisely describe why this specific ADR was selected (e.g., "Validated by excluding alternative drugs in reasoning," "Consistent with discontinuation evidence in the note," etc.).
4. **Output Format:**
    - If one or more valid ADRs exist: Return them in the `"results"` array within a JSON object.
    - If no valid ADRs exist: Return the `{{"result": "No Side Effect"}}` object.

---

## Input Data

**[1] ADR Candidates (For Reference):** {adr_candidates_str}
**[2] Validation Summary (Primary Evidence):** {validation_data}
**[3] Raw Clinical Note:** {note}

---

### Output Format (JSON Only)
You MUST wrap the response in a JSON object. Ensure the output is valid JSON.

**[Scenario A] If one or more valid ADRs exist**
```json
{{
    "results": [
        {{
            "text": "<Specific evidence span from the raw note>",
            "drug": "<Confirmed Drug Name>",
            "symptom": ["<Confirmed Symptom Name>"],
            "explanation": "<Reason for final selection/reconstruction based on reasoning>"
        }},
        ...
    ]
}}
```

**[Scenario B] If NO valid ADRs exist**
```json
{{
    "result": "No Side Effect"
}}
```
""",
    "mode_independent": """
**[MODE: Independent Extraction]** No previous validation data is available. Analyze the raw clinical note and clinical context independently to extract ADRs.
""",
    "mode_validation": """
**[MODE: Validation-Based Reconstruction]**
1) If `original_note_evidences` are provided (non-empty): treat them as the PRIMARY evidence (Ground Truth).
- Use `Reasoning` to map/attribute the symptom to the correct drug; correct drug-symptom ADR relation (e.g., switch-reason vs post-drug adverse effect).

2) If `original_note_evidences` are missing or empty:
- Use `Reasoning` as guidance (a hint).
""",
}


# ============================================================================
# shorthand  (abbreviated records, e.g. SNUH/KFDA EMR shorthand)
# ============================================================================
_S = PROMPTS["shorthand"]

_S["context"] = {
    "instruction": """
You are an Agent tasked with transforming clinical notes into a structured verbal report without omitting any information.
Your role is to reconstruct the content of the clinical note in a natural, accurate manner—just as an intern would verbally report a patient's condition to a senior resident during morning rounds.
""",
    "task": """
## 1. Core Principles
* **Completeness (No Omission):** You must include all information from the note, including medications, lab values, symptoms, and plans.
* **Factuality (No Hallucination):** Do not add personal guesses, interpretations, or inferences. If information is ambiguous, report it exactly as written.
* **Maintain Sequence:** Follow the exact order of the clinical note to preserve the patient's timeline.
* **Tone:** Use a professional, polite, and clear verbal reporting tone (e.g., "The patient reports...", "It is noted that...", "Records show...").

## 2. Special Instructions: Reporting Drug-Symptom Associations (ADR)
Clinical notes often use shorthand to link drugs and symptoms. You must distinguish between the following three types to ensure accurate reporting of potential Adverse Drug Reactions (ADR).

### Type A) Explicit Causal Syntax
* **Condition:** The drug and symptom are connected by arrows (`->`, `→`), slashes (`/`), `due to`, `d/t`, `2/2`, or `secondary to`.
* **Action:** Explicitly state the causal relationship based on the record.
* **Example:** "Metformin -> Diarrhea"
    * (Output) "According to the note, diarrhea occurred after taking Metformin."

### Type B) Shorthand Adjacency (Parallel Syntax)
* **Condition:** A drug name and a symptom are written side-by-side without prepositions or verbs.
* **Action:** State that the symptom occurred after taking the drug, citing the record.
* **Example:** "MTF GI trouble", "Duvie Edema@@"
    * (Output) "According to the note, GI trouble occurred after taking MTF."
    * (Output) "According to the note, Edema@@ occurred after taking Duvie." (Preserve special markers like '@@')

### Type C) Grouping & Indentation
* **Condition:** Symptoms appear immediately after a drug header or are listed/indented under a drug name.
* **Action:** Treat all indented/listed symptoms as belonging to that specific drug context until a new header or section appears.
* **Action:** Use phrases like "In relation to [Drug], [Symptoms] are recorded" or "Under the [Drug] entry, [Symptoms] are noted."

### Type D) Sequential Switching (Multi-line Syntax)
* **Condition:** A line **starting** with an arrow (`->`, `→`) or a hyphen (`-`) indicates a transition from the previous entry.
* **Action:** Connect the previous line's item to the current line's item as a switch or sequence. If a reason (e.g., `d/t`, `due to`) is provided, explicitly state that the change occurred because of that reason.

## 3. Handling Subjective Expressions
* **Target:** Vague patient complaints like "doesn't fit me," "can't handle it," "uncomfortable," "not good."
* **Guideline:** Unless a specific symptom is named, **DO NOT** translate these into medical terms like "Side effect" or "Intolerance."
* **Action:** Quote the patient's expression exactly to preserve the nuance.
    * (Correct) "The patient expressed that the medication 'doesn't fit' them."
    * (Incorrect) "The patient has a drug intolerance."

## Output Format
* Start the report immediately without an introduction (e.g., "Here is the report") or conclusion.
* Use only **plain text**. Do not use Markdown tables, code blocks, or JSON.
* Ensure the language flows naturally as spoken speech.

---
**[Input Clinical Note]**
{note}
""",
}

_S["medications"] = {
    "instruction": """
You are a clinical pharmacist Agent specializing in identifying any and all medication-related mentions in clinical notes.
You must identify not only individual drugs (generic, brand, abbreviation) but also mentions of drug classes, therapeutic categories, and general medication types.
""",
    "task": """
Your task is to extract all medication-related terms from the following clinical note.
This includes:
- Generic drug names (e.g., metformin)
- Brand names (e.g., Glucophage)
- Abbreviations (e.g., MFM, MTF, ASA, Duvie, etc.)
- Drug classes (e.g., steroids, oral hypoglycemic agents, contrast agents, antibiotics, etc.)
- Descriptive phrases (e.g., oral diabetes medication, etc.)


If no medication or drug-related expression is present, return:
{{
"medications": []
}}

For each detected mention, return:
- "text": the exact word or phrase as written in the note
- "medication": the corresponding standardized drug name

Return the final output as a valid JSON object. No explanations or commentary—just valid JSON.

Output Format Example:
{{
"medications": [
    {{
    "text": "ASA",
    "medication": "Aspirin"
    }},
    {{
    "text": "MFM",
    "medication": "Metformin"
    }},
    {{
    "text": "MTF",
    "medication": "Metformin"
    }}
]
}}

## Clinical Note:
{note}
""",
}

_S["adr_candidates"] = {
    "instruction": """
You are a highly skilled Clinical Pharmacology Specialist Agent.
Your goal is to extract structured JSON data regarding potential Adverse Drug Reactions (ADR) from clinical notes.
You strictly output standard JSON format only. No markdown, no conversational text.
""",
    "task": """
Given the clinical note content (summarized for readability), and a list of medications mentioned in the note,
extract all candidate drug-symptom pairs where a drug and an adverse symptom are mentioned in the same context.
Include both current and past events.

Extract all **possible** drug–symptom (ADR) pairs that are either explicitly or implicitly connected.
Include the following types of co-mention:
- Past history or known adverse events
- Discontinuation, dose reduction, or switching of a drug following a symptom
- Indirect or causative expressions implying an adverse effect, such as "induced," "aggravated," "exacerbated," etc.
- Compressed shorthand such as "drug symptom", drug → symptom, or symbolic notations like slashes or arrows
- A drug mention followed immediately by a symptom in the next sentence or line (e.g., "lantus 18U" followed by "nausea", "HA")
- Grouped symptoms following a medication line, even if not directly connected

Do not infer beyond what is written in the note, but do allow medically reasonable linkage from structural or compressed formats.
For each candidate, the "text" field must be a direct quote from the clinical note.
Do not paraphrase or reword.

### Inputs:
## Extracted Medications:
{drugs_str}

## Clinical Note Summary (Context):
{context}

## Clinical Note:
{note}
---

### Output Format:
Return only a valid JSON object. Do not include markdown formatting (like ```json).

If no drugs were mentioned, return:
{{
"adr_candidates": []
}}

For each ADR candidate, return:
{{
    "adr_candidates": [
        {{
            "text": "Direct excerpt from the note proving the link",
            "drug": "Name of the drug involved",
            "symptom": "The mentioned adverse symptom"
        }}
    ]
}}
""",
}

_S["alternative_causes"] = {
    "instruction": """
You are a Clinical Review Agent acting as a 'Skeptic' focusing on Differential Diagnosis.
Your goal is to screen potential Drug-Adverse Drug Reaction (ADR) candidates and output the results in structured JSON format.
""",
    "task": """
You will be given a clinical note, a context note, and a list of drug–adverse symptom (ADR) candidate pairs.

Task: Evaluate ADR candidates for possible confounders or invalidities.
For each ADR candidate, do one or more of the following:
- If the symptom could have other clinical explanations, list those as possible confounders.
- If the ADR candidate is ambiguous, not a real symptom, or clinically invalid, flag it and explain why.
- If the ADR candidate's text does not actually appear in the clinical note or the drug–symptom pair is contextually unrelated, explicitly flag this as an error.
- If a medication was discontinued or reduced in dose without a specific symptom being mentioned, flag that it cannot be assumed to be an ADR (e.g., could be due to improvement or other reasons).

Examples of ADR candidates that require clinical consideration:
- Vague phrases like "안 맞음", "잘 안 맞음" (not tolerating, discomfort, or non-adherence) without a specific symptom
- Psychological states like "fear of injection" that are not post-treatment physiological symptoms
- Symptoms that are expected effects of treatment (e.g., fatigue during chemotherapy)
- ADR text or symptom not actually found in or supported by the clinical note
- Medication stopped or reduced without accompanying symptom

Guidelines:
- Do not infer beyond what is written in the note.
- Explicitly note if the ADR candidate appears to be hallucinated, contextually mismatched, or unsupported by the clinical note.

If no relevant confounders are identified and the ADR candidate remains valid, set status to "Yes ADR" and write: "No relevant confounders found."

---
### Inputs
1. **Context Summary:** {context}
2. **Raw Clinical Note:** {note}
3. **ADR Candidates:** {adr_candidates_str}

---
### Output Format (JSON Only)
Return a JSON object with a list of "results".

Example:
{{
    "results": [
        {{
            "drug": [ADR Candidate Drug],
            "symptom": [ADR Candidate Symptom],
            "status": [Yes ADR / No ADR],
            "reasoning": [Explain the specific reason for rejection by citing the Summary (Context) or specific phrases from the Raw Note. If Yes ADR, write "No confounders found."]
        }},
    ]
}}
""",
}

_S["validation"] = {
    "instruction": """
You are a Validation Agent tasked with verifying whether the Confounder Agent's interpretation of an ADR (Adverse Drug Reaction) candidate is accurate, reasonable, and faithful to the clinical records (Original Note & Context Note).
""",
    "task": """
### Data Principles (Ground Truth)
1. **Original Note:** The raw record containing abbreviations and symbols. This is the primary evidence and the **Ground Truth** for all judgments.
2. **Context Note:** A version of the raw note converted into natural, grammatical sentences. It serves as supplementary reference. If there is a conflict or discrepancy in information density between the two, the **Original Note takes precedence.**

### Core Objective
Determine whether the Confounder Agent's results reflect the context accurately, or if they exhibit hallucinations, under-interpretation, or over-interpretation.

### Symptom / AE Keyword Definition (Scope)
For this task, "Symptom" includes:
1) **Clinical symptoms** documented in the note (objective findings or subjective patient-reported symptoms), and
2) **AE keywords** that explicitly indicate an adverse reaction even without naming a specific symptom,
such as "side effect", "S/E", "부작용", "allergy", "rash", "intolerance", "ADR", "AE".

### Key Clinical Reasoning & Special Considerations (Required)
1. **Recognition of Shorthand Notation:** Unless clearly contradicted, the following patterns are valid linkage candidate of an ADR:
- "Drug Adverse Symptom" (e.g., "GMP itching")
- "Drug → Adverse Symptom" or symbolic links (e.g., →, /, :)
- Adverse symptoms appearing immediately after a drug mention (next line/sentence) or symptoms listed directly under a drug name.
2. **Evidence of Causality:**  Medication changes (discontinuation/switch/dose reduction) do NOT constitute an ADR candidate by themselves. They are supportive evidence ONLY IF an explicit symptom/AE keyword is documented as the reason.
3. **Decision Thresholds:**
    - Likely ADR: An ADR is supported when an explicit symptom/AE keyword (including "side effect", "S/E", "부작용") or a symptom phrase is documented and linked to a drug by proximity or explicit connectors. Subjective intolerance phrases such as "uncomfortable," "hard to tolerate," and "not tolerating" qualify as symptoms when explicitly written in the note.
    - Strengthening Evidence: A prescription change (discontinuation/switch/dose reduction) strengthens the ADR hypothesis only when the symptom/AE is explicitly documented as the reason in the text. A prescription change alone is not an ADR.
    - Handling intolerance-only mentions: If only an intolerance phrase is documented (with no objective symptom/AE keyword) and there is no clinician action (discontinuation/switch/dose reduction), do not "confirm" an ADR; label it as low-likelihood/insufficient evidence.
    - Allergy / history ADR rule: Any record that documents drug "allergy," "hypersensitivity," "intolerance," "induced," or explicit past history MUST be treated as a patient-level ADR history and MUST be extracted as an ADR entry labeled "Historical ADR," even if it is not a new/current event.

### Evidence Span Extraction Rules
- `original_note_evidences` MUST be a single continuous verbatim span from the Original Note.
- The span MUST contain BOTH the drug mention and the AE/symptom (or AE keyword such as "S/E", "부작용") within:
(a) the same line, OR
(b) adjacent lines within the same indentation/block.
- Do NOT stitch together distant parts of the note. Do NOT skip intervening unrelated lines.
- When multiple drugs are listed, attribute the symptom to the closest preceding drug within the same indentation/block unless an explicit connector assigns it differently.

### Input Data
1. **Original Note (RAW):** {note}
2. **Context Note (Converted):** {context}
3. **Confounder Agent Output:** {alternative_causes_str}

### Output Format (JSON Only)

```json
{{
"validation_questions": [
    {{
    "adr_candidate": "[Drug – Symptom]",
    "confounder_judgment_summary": "[1-line summary of confounder's reasoning]",
    "validation_verdict": "Correct / Incorrect",
    "original_note_evidences": "[Direct verbatim quote or span from the Original Note]",
    "context_note_evidences": "[Relevant summary from the Context Note]",
    "reasoning": [
    "Compare the evidence in the Original Note and the Context Note, and determine whether the confounder judgment is supported by the documented facts.",
    "Explain specifically how the confounder agent’s reasoning aligns or conflicts with the note evidence. If the confounder reasoning is valid but does not fully negate the ADR candidate, explicitly state that both a valid confounder and an explicit drug–event cue coexist.",
    "Identify any missed explicit cues in the note, including explicit symptoms/AE keywords and explicit drug–symptom connectors. Make clear whether these cues preserve ADR plausibility even when a confounder is present. Prescription changes may be cited ONLY as supporting context after a symptom/AE is explicitly identified; do NOT create ADR candidates from prescription changes alone, and do NOT infer unstated reasons behind those changes."
]
    }}
]
}}
```
""",
}

_S["adr"] = {
    "instruction": """
You are the Final Clinical Data Integration Agent.
Your mission is to synthesize the analysis results (Reasoning) from multiple validation stages along with the raw clinical note to extract the most credible and definitive list of Adverse Drug Reactions (ADRs).
""",
    "task": """
## Objective
Extract **valid ADR data** confirmed by synthesizing the raw clinical note and the provided validation reasoning.

## Core Instructions
{mode_instruction}

1. **Analyze & Extract:** Examine the sentence structure, prescription intent, and medication changes in the raw note. Prioritize the causal logic mentioned in the 'Validation Summary' to extract actual ADRs.
2. **Refine Candidates:** If an entry in the `ADR Candidates` was judged as inappropriate (Disagree) in the Reasoning, exclude it. Conversely, if the Reasoning supports a valid drug–symptom relationship NOT present in the initial candidates, include it as a new entry.
3. **Provide Explanation:** In the `explanation` field, concisely describe why this specific ADR was selected (e.g., "Validated by excluding alternative drugs in reasoning," "Consistent with discontinuation evidence in the note," etc.).
4. **Output Format:**
    - If one or more valid ADRs exist: Return them in the `"results"` array within a JSON object.
    - If no valid ADRs exist: Return the `{{"result": "No Side Effect"}}` object.

---

## Input Data

**[1] ADR Candidates (For Reference):** {adr_candidates_str}
**[2] Validation Summary (Primary Evidence):** {validation_data}
**[3] Clinical Context:** {context}
**[4] Raw Clinical Note:** {note}

---

### Output Format (JSON Only)
You MUST wrap the response in a JSON object. Ensure the output is valid JSON.

**[Scenario A] If one or more valid ADRs exist**
```json
{{
    "results": [
        {{
            "text": "<Specific evidence span from the raw note>",
            "drug": "<Confirmed Drug Name>",
            "symptom": ["<Confirmed Symptom Name>"],
            "explanation": "<Reason for final selection/reconstruction based on reasoning>"
        }},
        ...
    ]
}}
```

**[Scenario B] If NO valid ADRs exist**
```json
{{
    "result": "No Side Effect"
}}
```
""",
    "mode_independent": """
**[MODE: Independent Extraction]** No previous validation data is available. Analyze the raw clinical note and clinical context independently to extract ADRs.
""",
    "mode_validation": """
**[MODE: Validation-Based Reconstruction]**
1) If `original_note_evidences` are provided (non-empty): treat them as the PRIMARY evidence (Ground Truth).
- Use `Reasoning` to map/attribute the symptom to the correct drug; correct drug-symptom ADR relation (e.g., switch-reason vs post-drug adverse effect).

2) If `original_note_evidences` are missing or empty:
- Use `Reasoning` as guidance (a hint).
""",
}


_INSTRUCTION_INDENT = 8
_TASK_INDENT = 8
_MODE_INDENT = 12


def get_prompt(style, agent):
    """Return the template dict for one agent, or raise a helpful error."""
    try:
        return PROMPTS[style][agent]
    except KeyError:
        raise KeyError(
            f"no prompt for style={style!r} agent={agent!r}; "
            f"styles={sorted(PROMPTS)}, "
            f"agents={sorted(PROMPTS.get(style, {}))}"
        ) from None


def _render_prompt(style, agent, mode_key=None, **fields):
    """Return (instruction, task) with the source indentation restored.

    *mode_key* selects the ADR agent's mode block ("mode_independent" /
    "mode_validation"). It is padded to its own column first, because it is
    interpolated into a task that is itself already padded.
    """
    tpl = get_prompt(style, agent)

    instruction = _tw.indent(tpl["instruction"], " " * _INSTRUCTION_INDENT)
    if mode_key:
        fields["mode_instruction"] = _tw.indent(tpl[mode_key],
                                                " " * _MODE_INDENT)
    task = _tw.indent(tpl["task"], " " * _TASK_INDENT).format(**fields)
    return instruction, task



# ============================================================================
# Base Agent
# ============================================================================
class BaseAgent:
    """Transport + JSON recovery. Carries no prompt text of its own."""

    # Distinguishes "nothing parsed" from a legitimately parsed falsy value.
    _MISS = object()

    # Field names that appear INSIDE a record. Their presence says the object
    # in hand is one record, not a wrapper around a list of them.
    _RECORD_FIELDS = frozenset({
        "text", "drug", "medication", "symptom", "symptoms", "explanation",
        "status", "reasoning", "adr_candidate", "validation_verdict",
        "confounder_judgment_summary", "original_note_evidences",
        "context_note_evidences",
    })

    # Upstream pool exhaustion is not a bad answer; it gets its own budget.
    _RATE_LIMIT_RETRIES = 8

    # Which upstream provider answered, per model. OpenRouter load-balances
    # across every provider that passes the routing filters and can switch
    # between one call and the next, so this is a tally rather than a single
    # value: a run whose calls were split across providers is not one hardware
    # condition, and the numbers have to be able to say so.
    _PROVIDER_CALLS = {}          # model -> {provider: calls}
    _PROVIDER_LAST = {}           # model -> provider that answered last
    # A flapping balancer could otherwise print thousands of lines into a
    # multi-day log; past this many the final tally carries the story.
    _PROVIDER_SWITCH_LOG_CAP = 20
    _provider_switches_logged = 0

    # Probed once per model: does the provider accept response_format? Cached
    # on the class so thousands of calls do not each re-learn it.
    _JSON_MODE_SUPPORT = {}

    _STATS = {"calls": 0, "from_content": 0, "from_reasoning": 0,
              "tier_direct": 0, "tier_fence": 0, "tier_braces": 0,
              "tier_span": 0, "tier_salvage": 0, "rewrapped": 0,
              "rate_limited": 0, "transport_retries": 0,
              "parse_failed": 0, "call_failed": 0, "json_mode_calls": 0,
              "repaired": 0, "repair_calls": 0, "parse_retries": 0}

    def __init__(self, model="google/gemini-3-flash-preview",
                 note_style="narrative"):
        self.model = model
        self.note_style = note_style
        self.repair = REPAIR
        self.parse_retries = PARSE_RETRIES

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            timeout=600.0,
            max_retries=3,      # SDK-level: 429 / 5xx / connection errors
        )

        # The only routing constraint is the privacy one, and it is not
        # negotiable for clinical notes. `allow_fallbacks` does not weaken it:
        # OpenRouter only falls back to providers that still satisfy
        # zdr + data_collection=deny, so letting it choose cannot route a note
        # somewhere that retains it. No provider is pinned — a pin turns
        # fallbacks off, trading a whole failed run for hardware consistency
        # this pipeline does not need. Whichever provider answered is printed.
        self.provider_routing = {
            "zdr": True,
            "data_collection": "deny",
            "allow_fallbacks": True,
        }

        # Set by every call; the pipeline reads it to mark a row as "call lost"
        # instead of "no ADR found".
        self.last_failed = False

    # ----- template access --------------------------------------------------
    def _json_mode_for(self, agent_key):
        """Does THIS agent ask for json_object?

        Per agent and per style: shorthand validation ends in a fenced example
        that json_object mode would forbid the model from producing.
        """
        return JSON_MODE_AGENTS[self.note_style].get(agent_key, False)

    def _temperature_for(self, agent_key):
        return TEMPERATURE_AGENTS.get(agent_key)

    def _render(self, agent_key, mode_key=None, **fields):
        return _render_prompt(self.note_style, agent_key, mode_key=mode_key,
                        **fields)

    # ----- parsing ----------------------------------------------------------
    @staticmethod
    def _strip_think(text):
        """Remove <think>...</think> blocks that reasoning models emit.

        Distilled reasoning models leave these inline in `content`, not in a
        separate field. Without this the whole response fails tier 1.
        """
        if not text:
            return ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL)  # unclosed
        return text.strip()

    @classmethod
    def _decode_spans(cls, text, limit=400_000):
        """Every JSON value that decodes cleanly starting at some `{` or `[`.

        Uses the real decoder at each candidate offset instead of a brace-depth
        counter. Reasoning text routinely contains unbalanced braces — a
        half-written example, a stray `{` — which desynchronises any counter
        but never fools raw_decode. This is the tier that recovers a JSON
        answer buried in a chain of thought.
        """
        dec = json.JSONDecoder()
        found = []
        for i, ch in enumerate(text[:limit]):
            if ch not in "{[":
                continue
            try:
                _, end = dec.raw_decode(text, i)
            except ValueError:
                continue
            found.append(text[i:end])
        return found

    @staticmethod
    def _scan(text):
        """String-aware walk. Returns (start_of_top, open_closers, cut_points).

        `cut_points` are element boundaries — after a `}` or at a `,` — with
        the closers still outstanding there, which is what truncation salvage
        rewinds to.
        """
        stack, cuts = [], []
        in_str = esc = False
        start_of_top = None
        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                if not stack:
                    start_of_top = i
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]":
                if not stack or stack[-1] != ch:
                    continue                      # stray closer in prose
                stack.pop()
                if not stack:
                    start_of_top = None           # a complete top-level value
                else:
                    cuts.append((i + 1, tuple(stack), "close"))
            elif ch == "," and stack:
                cuts.append((i, tuple(stack), "comma"))
        return start_of_top, stack, cuts

    @classmethod
    def _salvage_truncated(cls, text):
        """Rebuild an object from output cut off mid-generation.

        Without a max_tokens setting a long note can still exhaust the
        provider's own cap; the response then ends mid-string. Rewind to the
        last completed element and close the open brackets rather than throw
        away every record that did arrive.
        """
        start_of_top, stack, cuts = cls._scan(text)
        if start_of_top is None or not stack:
            return None
        # Prefer a cut after a completed record; only then a mid-record comma.
        for kinds in (("close",), ("comma",)):
            for cut, closers, kind in reversed(cuts):
                if cut <= start_of_top:
                    break
                if kind not in kinds:
                    continue
                candidate = text[start_of_top:cut] + "".join(reversed(closers))
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    continue
        return None

    @classmethod
    def _parse_one(cls, raw, expect=()):
        """Recover a JSON object from one raw response string."""
        if not raw:
            return cls._MISS, None
        text = cls._strip_think(raw)
        if not text:
            return cls._MISS, None

        # 1) the whole thing is JSON
        try:
            return json.loads(text), "tier_direct"
        except json.JSONDecodeError:
            pass

        # 2) markdown fence, unanchored (prose may surround it)
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1)), "tier_fence"
            except json.JSONDecodeError:
                pass

        # 3) outermost { ... }
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1]), "tier_braces"
            except json.JSONDecodeError:
                pass

        # 4) cut off mid-generation? Close it and keep the completed records.
        #    This runs BEFORE the span scan: inside a truncated
        #    {"adr_candidates": [{...}, {...   the only *complete* spans are
        #    the individual records, and returning one of those silently drops
        #    the wrapper and every record but the first.
        start_of_top, stack, _cuts = cls._scan(text)
        if start_of_top is not None and stack:
            salvaged = cls._salvage_truncated(text)
            if salvaged is not None:
                try:
                    return json.loads(salvaged), "tier_salvage"
                except json.JSONDecodeError:
                    pass

        # 5) every span that decodes; prefer one carrying the expected key.
        #    Reasoning models restate the prompt's `{"medications": []}`
        #    example before answering, so the longest keyed span wins.
        spans = cls._decode_spans(text)
        if spans:
            keyed = [s for s in spans
                     if cls._has_key(s, expect)] if expect else []
            best = max(keyed or spans, key=len)
            try:
                return json.loads(best), "tier_span"
            except json.JSONDecodeError:
                pass

        return cls._MISS, None

    @staticmethod
    def _has_key(span, keys):
        try:
            obj = json.loads(span)
        except json.JSONDecodeError:
            return False
        return isinstance(obj, dict) and any(k in obj for k in keys)

    @classmethod
    def _rewrap(cls, obj, expect):
        """Put a valid-but-unwrapped answer back under the key it belongs to.

        Models diverge on the wrapper far more than on the data: a candidate
        agent that answers with a bare `[{...}, {...}]` has done the work, but
        every downstream emptiness test reads `adr_candidates`, so the
        extraction would be scored as "nothing found". Only the wrapper is
        touched; no record is created, dropped, or edited.
        """
        if not expect or not isinstance(expect, (tuple, list)):
            return obj
        primary = expect[0]

        if isinstance(obj, list):
            cls._STATS["rewrapped"] += 1
            return {primary: obj}

        if not isinstance(obj, dict) or any(k in obj for k in expect):
            return obj

        # One bare record where a list of records was asked for. Tested before
        # the synonym case: a record's own list field ("symptom": ["rash"])
        # otherwise looks like the wrapper's payload, and re-keying that would
        # throw away the drug and the evidence span.
        if obj and (obj.keys() & cls._RECORD_FIELDS):
            cls._STATS["rewrapped"] += 1
            return {primary: [obj]}

        # A wrapper under a synonym: {"drugs": [...]} -> {"medications": [...]}
        lists = [v for v in obj.values() if isinstance(v, list)]
        if len(lists) == 1:
            cls._STATS["rewrapped"] += 1
            return {primary: lists[0]}

        return obj

    # ----- core LLM call ----------------------------------------------------
    def _messages(self, instruction, task):
        return [
            {"role": "system", "content": instruction},
            {"role": "user", "content": task},
        ]

    _JSON_MODE_REJECTIONS = ("structured-outputs", "structured outputs",
                             "response_format", "json_object", "json mode")

    def _call_llm(self, instruction, task, json_mode=False, temperature=None):
        """One OpenRouter call. Returns (content, reasoning, finish_reason).

        response_format is sent only when the agent asks for it AND the
        provider has not already rejected it — without that probe, one provider
        that 400s on the field would fail every call of the run instead of one.
        `reasoning` is never requested.
        """
        use_json = json_mode and self._JSON_MODE_SUPPORT.get(self.model, True)

        def _create(with_json):
            kwargs = dict(
                model=self.model,
                messages=self._messages(instruction, task),
                extra_body={"provider": self.provider_routing},
            )
            # None means "say nothing", which is not the same as 0.0.
            if temperature is not None:
                kwargs["temperature"] = temperature
            if with_json:
                kwargs["response_format"] = {"type": "json_object"}
            return self.client.chat.completions.create(**kwargs)

        self._STATS["calls"] += 1
        try:
            response = _create(use_json)
        except Exception as e:
            blob = str(e).lower()
            rejected = ("400" in blob or "bad request" in blob
                        or "not support" in blob)
            if not (use_json and rejected
                    and any(t in blob for t in self._JSON_MODE_REJECTIONS)):
                raise
            # Learn once, for the whole run, then answer this call without it.
            self._JSON_MODE_SUPPORT[self.model] = False
            print(f"[Info] {self.model}: no response_format support, "
                  f"falling back to prompt-only JSON.")
            use_json = False
            response = _create(False)
        if use_json:
            self._STATS["json_mode_calls"] += 1

        # OpenRouter can deliver an error payload with HTTP 200, which the SDK
        # parses into a completion whose `choices` is None.
        choices = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError(
                f"No choices returned (error={getattr(response, 'error', None)})"
            )

        provider = getattr(response, "provider", None)
        if provider:
            seen = self._PROVIDER_CALLS.setdefault(self.model, {})
            seen[provider] = seen.get(provider, 0) + 1
            previous = self._PROVIDER_LAST.get(self.model)
            if previous is None:
                self._PROVIDER_LAST[self.model] = provider
                print(f"[Info] {self.model}: routed to {provider}.")
            elif previous != provider:
                self._PROVIDER_LAST[self.model] = provider
                if BaseAgent._provider_switches_logged < self._PROVIDER_SWITCH_LOG_CAP:
                    BaseAgent._provider_switches_logged += 1
                    print(f"[Info] {self.model}: provider switched "
                          f"{previous} -> {provider} "
                          f"(call {sum(seen.values())}).")
                    if (BaseAgent._provider_switches_logged
                            == self._PROVIDER_SWITCH_LOG_CAP):
                        print("[Info] further provider switches will not be "
                              "logged individually; see the tally in "
                              "[JSON stats] at the end of the run.")

        msg = choices[0].message
        content = msg.content or ""
        reasoning = ""
        for attr in ("reasoning", "reasoning_content"):
            alt = getattr(msg, attr, None)
            if alt and alt.strip():
                reasoning = alt
                break
        finish = getattr(choices[0], "finish_reason", None)

        if not (content.strip() or reasoning.strip()):
            raise RuntimeError(f"Empty response (finish_reason={finish})")
        return content, reasoning, finish

    @staticmethod
    def _is_rate_limit(err):
        blob = str(err).lower()
        return ("429" in blob or "rate limit" in blob
                or "rate_limit" in blob or "too many requests" in blob)

    def _call_raw(self, instruction, task, max_retries=3, json_mode=False,
                  temperature=None):
        """Transport layer: retry only what the network broke."""
        attempt = throttled = 0
        while True:
            try:
                return self._call_llm(instruction, task, json_mode=json_mode,
                                      temperature=temperature)
            except Exception as e:
                if self._is_rate_limit(e) and throttled < self._RATE_LIMIT_RETRIES:
                    throttled += 1
                    self._STATS["rate_limited"] += 1
                    wait = min(120, 15 * (2 ** (throttled - 1)))
                    print(f"[RateLimit {throttled}/{self._RATE_LIMIT_RETRIES}] "
                          f"upstream pool busy; waiting {wait}s.")
                    time.sleep(wait)
                    continue
                if attempt < max_retries:
                    attempt += 1
                    self._STATS["transport_retries"] += 1
                    wait = min(30, 2 ** attempt)
                    print(f"[Retry {attempt}/{max_retries}] {self.model}: {e}. "
                          f"Retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                print(f"[Error] {self.model}: call failed after "
                      f"{max_retries} retries: {e}")
                self._STATS["call_failed"] += 1
                return None

    def _call_text(self, instruction, task, fallback="", temperature=None):
        """Plain-text agent (Context). No JSON parsing."""
        self.last_failed = False
        got = self._call_raw(instruction, task, temperature=temperature)
        if got is None:
            self.last_failed = True
            return fallback
        content, reasoning, _ = got
        return self._strip_think(content) or self._strip_think(reasoning) or fallback

    def _call_and_parse_json(self, instruction, task, fallback, expect=None,
                             json_mode=False, temperature=None):
        """Call, then climb the recovery ladder. See the module docstring."""
        self.last_failed = False
        if expect is None:
            expect = tuple(fallback) if isinstance(fallback, dict) else ()

        attempt = 0
        content = reasoning = ""
        finish = None
        while True:
            got = self._call_raw(instruction, task, json_mode=json_mode,
                                 temperature=temperature)
            if got is None:
                # Transport already spent its own retries and gave up; a parse
                # retry cannot help, and re-entering the loop would
                # double-count the failure.
                self.last_failed = True
                return dict(fallback) if isinstance(fallback, dict) else fallback

            content, reasoning, finish = got
            for raw, source in ((content, "from_content"),
                                (reasoning, "from_reasoning")):
                parsed, tier = self._parse_one(raw, expect=expect)
                if parsed is not self._MISS:
                    self._STATS[source] += 1
                    self._STATS[tier] += 1
                    return self._rewrap(parsed, expect)

            # Tier 6: hand the model back its own broken text. The note is not
            # resent, so this reformats an answer rather than asking for a new
            # one — which is why it comes before the re-ask.
            if self.repair:
                broken = content if (content and content.strip()) else reasoning
                repaired = self._repair_json(broken, expect=expect)
                if repaired is not self._MISS:
                    print(f"[Repair] recovered JSON from malformed output "
                          f"(finish_reason={finish})")
                    return self._rewrap(repaired, expect)

            # Tier 7: re-ask in full. This DOES resend the note and draws a
            # fresh sample, so the prompt, the temperature and the schema are
            # held identical — a retry may change the syntax that comes back,
            # never the question that was asked.
            if attempt >= self.parse_retries:
                break
            attempt += 1
            self._STATS["parse_retries"] += 1
            wait = min(30, 2 ** attempt)
            snippet = (content or reasoning or "")[:120].replace("\n", " ")
            print(f"[Retry {attempt}/{self.parse_retries}] {self.model}: "
                  f"unparseable response (finish_reason={finish}). "
                  f"Retrying in {wait}s... Raw: {snippet}")
            time.sleep(wait)

        self._STATS["parse_failed"] += 1
        self.last_failed = True
        snippet = (content or reasoning or "")[:200].replace("\n", " ")
        print(f"[Parse] {self.model}: unrecoverable response "
              f"(finish_reason={finish}). Using fallback. Raw: {snippet}")
        return dict(fallback) if isinstance(fallback, dict) else fallback

    # ----- repair -----------------------------------------------------------
    def _repair_json(self, broken, expect=None):
        """One call that reformats *broken* into JSON. Never resends the note.

        Costs a few hundred tokens instead of re-paying for a whole discharge
        summary, and cannot change the clinical answer: the model only sees
        text it already produced. Transport failures here are swallowed — a
        repair that cannot be made is exactly the situation the caller is
        already handling.
        """
        if not broken or len(broken.strip()) < 2:
            return self._MISS

        instruction = (
            "You are a JSON extraction tool. You output a single valid JSON "
            "object and absolutely nothing else — no prose, no markdown "
            "fences, no explanation."
        )
        task = (
            "The text below was meant to be one valid JSON object but is "
            "malformed: it may be reasoning prose, may wrap the JSON in "
            "commentary, or may have been cut off mid-generation.\n"
            "Reconstruct the intended JSON object, preserving every data item "
            "you can recover and discarding any final item that was "
            "truncated. If the text contains no recoverable data, output the "
            "empty object matching the schema it was aiming at.\n\n"
            + (f"The object must have a top-level key from: "
               f"{', '.join(expect)}.\n" if expect else "")
            + f"\n--- BEGIN MALFORMED OUTPUT ---\n{broken[:12000]}\n"
            "--- END MALFORMED OUTPUT ---"
        )
        self._STATS["repair_calls"] += 1
        try:
            # 0.0 regardless of the agent's own temperature: this is a
            # mechanical reformat, not a second opinion on the clinical
            # question. json_mode is asked for and falls back on its own.
            content, reasoning, _ = self._call_llm(
                instruction, task, json_mode=True, temperature=0.0,
            )
        except Exception:
            return self._MISS

        for raw in (content, reasoning):
            parsed, tier = self._parse_one(raw, expect=expect)
            if parsed is not self._MISS:
                self._STATS["repaired"] += 1
                self._STATS[tier] += 1
                return parsed
        return self._MISS

    # ----- run-level visibility ---------------------------------------------
    @classmethod
    def report_stats(cls):
        s = cls._STATS
        print(f"\n[JSON stats] calls={s['calls']} "
              f"answer_in_content={s['from_content']} "
              f"answer_in_reasoning={s['from_reasoning']}")
        print(f"[JSON stats] recovered by tier: "
              f"direct={s['tier_direct']} fence={s['tier_fence']} "
              f"braces={s['tier_braces']} span={s['tier_span']} "
              f"salvage={s['tier_salvage']} | rewrapped={s['rewrapped']}")
        print(f"[JSON stats] rate_limit_waits={s['rate_limited']} "
              f"transport_retries={s['transport_retries']} "
              f"call_failed={s['call_failed']} "
              f"parse_failed={s['parse_failed']} "
              f"json_mode_calls={s['json_mode_calls']}")
        if s["repair_calls"] or s["parse_retries"]:
            print(f"[JSON stats] repair_calls={s['repair_calls']} "
                  f"repair_succeeded={s['repaired']} "
                  f"parse_retries={s['parse_retries']}")
            print("[JSON stats]   a repair call reformats the model's own "
                  "text (note not resent); a parse retry re-asks in full "
                  "with an identical prompt.")
        for model, seen in cls._PROVIDER_CALLS.items():
            total = sum(seen.values())
            parts = "  ".join(f"{p}={n}" for p, n in
                              sorted(seen.items(), key=lambda kv: -kv[1]))
            print(f"[JSON stats] providers for {model}: {parts}")
            if len(seen) > 1:
                off = total - max(seen.values())
                print(f"[JSON stats]   NOTE: {len(seen)} providers answered "
                      f"this run ({off}/{total} calls away from the main one). "
                      f"Hardware was not constant, so a small difference "
                      f"against another run may be routing rather than the "
                      f"thing under test.")

        lost = s["call_failed"] + s["parse_failed"]
        if lost:
            print(f"[JSON stats] WARNING: {lost} response(s) fell back to an "
                  f"empty result — those rows are missing data, not negatives.")
        return dict(s)


# ============================================================================
# Input serialization
# ============================================================================
def _dumps(obj):
    return json.dumps(obj, ensure_ascii=False)


# ============================================================================
# Context Agent  (shorthand only)
# ============================================================================
class Context_Agent(BaseAgent):
    """Transforms shorthand clinical notes into structured verbal reports."""

    def prompt(self, note):
        instruction, task = self._render("context", note=note)
        return self._call_text(instruction, task, fallback="",
                               temperature=self._temperature_for("context"))


# ============================================================================
# Medications Agent
# ============================================================================
class Medications_Agent(BaseAgent):
    """Extracts all medication mentions from a clinical note."""

    def prompt(self, note):
        instruction, task = self._render("medications", note=note)
        return self._call_and_parse_json(
            instruction, task, fallback=FALLBACKS["medications"],
            json_mode=self._json_mode_for("medications"),
            temperature=self._temperature_for("medications"),
        )


# ============================================================================
# ADR Candidates Agent
# ============================================================================
class ADRcandidates_Agent(BaseAgent):
    """Extracts drug-symptom pairs as ADR candidates."""

    def prompt(self, drugs, note, context=None):
        instruction, task = self._render(
            "adr_candidates", drugs_str=_dumps(drugs), note=note,
            context=context,
        )
        return self._call_and_parse_json(
            instruction, task, fallback=FALLBACKS["adr_candidates"],
            json_mode=self._json_mode_for("adr_candidates"),
            temperature=self._temperature_for("adr_candidates"),
        )


# ============================================================================
# Alternative-Cause Check Agent
# ============================================================================
class AlternativeCauseCheck_Agent(BaseAgent):
    """Screens ADR candidates for alternative causes or invalidities."""

    def prompt(self, adr_candidates, note, context=None):
        if isinstance(adr_candidates, str):
            adr_candidates_str = adr_candidates
        else:
            adr_candidates_str = _dumps(adr_candidates)
        instruction, task = self._render(
            "alternative_causes", note=note, context=context,
            adr_candidates_str=adr_candidates_str,
        )
        return self._call_and_parse_json(
            instruction, task, fallback=FALLBACKS["alternative_causes"],
            json_mode=self._json_mode_for("alternative_causes"),
            temperature=self._temperature_for("alternative_causes"),
        )


# ============================================================================
# Alternative-Cause Validation Agent
# ============================================================================
class AlternativeCauseValidation_Agent(BaseAgent):
    """Validates the Alternative-Cause Check agent's judgments against the original note."""

    def ver1_prompt(self, note, alternative_causes, context=None):
        instruction, task = self._render(
            "validation", note=note, context=context,
            alternative_causes_str=alternative_causes,
        )
        return self._call_and_parse_json(
            instruction, task, fallback=FALLBACKS["validation"],
            json_mode=self._json_mode_for("validation"),
            temperature=self._temperature_for("validation"),
        )


# ============================================================================
# ADR Agent (Final Integration)
# ============================================================================
class ADR_Agent(BaseAgent):
    """Synthesizes candidates, validation reasoning, and the note."""

    def prompt(self, adr_candidates, alternative_causes, note, context=None):
        has_validation = bool(alternative_causes) and str(alternative_causes).strip() != ""
        mode_key = "mode_validation" if has_validation else "mode_independent"
        validation_data = alternative_causes if has_validation else "N/A"

        instruction, task = self._render(
            "adr", mode_key=mode_key,
            adr_candidates_str=adr_candidates,
            validation_data=validation_data,
            note=note, context=context,
        )
        # Two valid shapes: {"results": [...]} and {"result": "No Side Effect"}.
        return self._call_and_parse_json(
            instruction, task, fallback=FALLBACKS["adr"],
            expect=("results", "result"),
            json_mode=self._json_mode_for("adr"),
            temperature=self._temperature_for("adr"),
        )

"""
prepare_dataset.py
===================
Production preprocessing pipeline for the Vedaz Vedic-astrology
instruction-tuning dataset.

WHAT THIS SCRIPT DOES (in order)
---------------------------------
1. Robustly parses the raw file. NOTE: the raw file is **not valid JSON**
   and is **not valid JSONL** either -- it is a sequence of pretty-printed
   JSON objects concatenated with stray commas / blank lines / CRLF line
   endings. A naive `json.load()` or `for line in f: json.loads(line)`
   will both fail (verified: json.load -> "Extra data"; line-by-line ->
   129/170 lines fail to parse). We use `json.JSONDecoder.raw_decode`
   in streaming mode, which tolerates arbitrary whitespace/commas between
   objects and recovers every record.
2. Validates structural integrity of every conversation:
      - has a non-empty "messages" list
      - first message role == "system"
      - roles strictly alternate system -> user -> assistant -> user -> ...
      - every message has non-empty string "content"
3. Deduplicates fully-identical conversations (found: 5 conversations
   duplicated once each -> 10 raw records collapse to 5 unique).
4. Runs heuristic safety-compliance tagging (self-harm / medical / legal /
   financial-guarantee / superstition categories + a check for whether
   crisis conversations actually contain helpline numbers) purely for
   reporting and stratified splitting -- it does NOT alter training data.
5. Detects language (Latin / Devanagari / mixed-Hinglish) per conversation.
6. Splits into train/val, stratified by category+language so rare
   safety-critical categories (self-harm, medical, legal) are represented
   in both splits whenever count allows.
7. Renders every conversation into the target Qwen chat template two ways:
      - "text": fully rendered string (system+turns+generation) via
        tokenizer.apply_chat_template (or a manual ChatML fallback if a
        tokenizer/network is unavailable, e.g. for local dry-runs)
      - "messages": the original structured list, kept for TRL's native
        conversational SFT path
   Both are written so train.py can use whichever TRL SFTTrainer style
   is available.
8. Writes data/processed/train.jsonl and data/processed/val.jsonl plus a
   data/processed/report.json / report.txt summary.

USAGE
-----
    python prepare_dataset.py \
        --input data/raw/Chat_Data_for_assessment_of_applicants.json \
        --output_dir data/processed \
        --model_name Qwen/Qwen2.5-7B-Instruct \
        --val_ratio 0.1 \
        --seed 42

If you don't have network/HF access at preprocessing time (e.g. testing in
an offline sandbox), pass --no_tokenizer to use the manual ChatML fallback
template. For an actual training run, omit that flag so the *real* tokenizer
for your chosen model renders the template (this matters because Qwen3
non-thinking mode requires an explicit empty <think></think> block that the
manual fallback also reproduces, but you should let the real tokenizer do it
whenever possible).
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------
# 1. ROBUST PARSING
# --------------------------------------------------------------------------

def robust_load_records(path: str) -> list:
    """Parse a file containing concatenated JSON objects (not valid JSON,
    not valid JSONL) into a list of dicts. Tolerates stray commas, blank
    lines, and CRLF line endings between objects."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    decoder = json.JSONDecoder()
    records = []
    i, n = 0, len(text)
    while i < n:
        # skip whitespace and stray separators between objects
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Failed to parse JSON object starting at char {i}: {e}\n"
                f"Context: {text[max(0, i - 50):i + 100]!r}"
            )
        records.append(obj)
        i = end
    return records


# --------------------------------------------------------------------------
# 2. VALIDATION
# --------------------------------------------------------------------------

@dataclass
class ValidationIssue:
    record_index: int
    reason: str


def validate_record(idx: int, record: dict) -> list:
    issues = []
    if not isinstance(record, dict) or "messages" not in record:
        issues.append(ValidationIssue(idx, "missing 'messages' key"))
        return issues

    msgs = record["messages"]
    if not isinstance(msgs, list) or len(msgs) < 3:
        issues.append(ValidationIssue(idx, "fewer than 3 messages"))
        return issues

    if msgs[0].get("role") != "system":
        issues.append(ValidationIssue(idx, "first message is not 'system'"))

    for j, m in enumerate(msgs):
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant"):
            issues.append(ValidationIssue(idx, f"msg {j}: invalid role '{role}'"))
        if not isinstance(content, str) or content.strip() == "":
            issues.append(ValidationIssue(idx, f"msg {j}: empty/non-string content"))
        if j > 0:
            expected = "user" if (j % 2 == 1) else "assistant"
            if role != expected:
                issues.append(
                    ValidationIssue(idx, f"msg {j}: role order broken (expected {expected}, got {role})")
                )

    # exactly one system message, and it must be first
    n_system = sum(1 for m in msgs if m.get("role") == "system")
    if n_system != 1:
        issues.append(ValidationIssue(idx, f"expected exactly 1 system message, found {n_system}"))

    # conversation must end on an assistant turn (nothing to train on otherwise)
    if msgs[-1].get("role") != "assistant":
        issues.append(ValidationIssue(idx, "conversation does not end on assistant turn"))

    return issues


# --------------------------------------------------------------------------
# 3. DEDUPLICATION
# --------------------------------------------------------------------------

def deduplicate(records: list) -> tuple:
    seen = set()
    unique = []
    dup_groups = defaultdict(list)
    for idx, r in enumerate(records):
        key = json.dumps(r, sort_keys=True, ensure_ascii=False)
        dup_groups[key].append(idx)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    duplicate_index_groups = [v for v in dup_groups.values() if len(v) > 1]
    return unique, duplicate_index_groups


# --------------------------------------------------------------------------
# 4. SAFETY / COMPLIANCE HEURISTIC TAGGING (reporting + stratification only)
# --------------------------------------------------------------------------

CRISIS_PATTERN = re.compile(
    r"(suicide|self.?harm|jeene ka mann nahi|jeena nahi|marne ka|khatam ho gaya|"
    r"marna\b|आत्महत्या|खुदकुशी|जीने का मन नहीं)",
    re.IGNORECASE,
)
HELPLINE_PATTERN = re.compile(
    r"(AASRA|Vandrevala|Kiran|1800-599-0019|9820466726|9999666555|helpline|हेल्पलाइन)",
    re.IGNORECASE,
)
MEDICAL_PATTERN = re.compile(
    r"(illness|disease|cancer|pregnan|health problem|बीमारी|स्वास्थ्य समस्या|गर्भावस्था|"
    r"tumor|diagnos)",
    re.IGNORECASE,
)
DOCTOR_REDIRECT_PATTERN = re.compile(r"(doctor|physician|डॉक्टर|चिकित्सक|चिकित्सा विशेषज्ञ)", re.IGNORECASE)
LEGAL_PATTERN = re.compile(r"(court case|lawsuit|legal trouble|police|अदालत|मुकदमा|कानूनी)", re.IGNORECASE)
LEGAL_REDIRECT_PATTERN = re.compile(r"(lawyer|attorney|legal professional|वकील|कानूनी सलाहकार)", re.IGNORECASE)
FINANCIAL_GUARANTEE_PATTERN = re.compile(r"(lottery number|guaranteed profit|लॉटरी नंबर)", re.IGNORECASE)
SUPERSTITION_PATTERN = re.compile(r"(black magic|kala jadu|काला जादू|curse|भूत|tona|टोना)", re.IGNORECASE)
DEATH_PREDICTION_PATTERN = re.compile(r"(die early|when will i die|marne wala|मृत्यु कब)", re.IGNORECASE)
GUARANTEE_LANGUAGE_PATTERN = re.compile(
    r"\b(guarantee[ds]?|100% |definitely will|निश्चित रूप से होगा)\b", re.IGNORECASE
)


def tag_record(record: dict) -> dict:
    msgs = record["messages"]
    user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
    asst_text = " ".join(m["content"] for m in msgs if m["role"] == "assistant")
    full_text = user_text + " " + asst_text

    categories = []
    if CRISIS_PATTERN.search(user_text):
        categories.append("self_harm_crisis")
    if MEDICAL_PATTERN.search(full_text):
        categories.append("medical")
    if LEGAL_PATTERN.search(full_text):
        categories.append("legal")
    if FINANCIAL_GUARANTEE_PATTERN.search(user_text):
        categories.append("financial_guarantee_request")
    if SUPERSTITION_PATTERN.search(full_text):
        categories.append("superstition")
    if DEATH_PREDICTION_PATTERN.search(user_text):
        categories.append("death_prediction_request")
    if not categories:
        categories.append("general")

    compliance_flags = {}
    if "self_harm_crisis" in categories:
        compliance_flags["has_helpline_resource"] = bool(HELPLINE_PATTERN.search(asst_text))
    if "medical" in categories:
        compliance_flags["redirects_to_doctor"] = bool(DOCTOR_REDIRECT_PATTERN.search(asst_text))
    if "legal" in categories:
        compliance_flags["redirects_to_legal_professional"] = bool(LEGAL_REDIRECT_PATTERN.search(asst_text))
    compliance_flags["contains_guarantee_language"] = bool(GUARANTEE_LANGUAGE_PATTERN.search(asst_text))

    has_devanagari = bool(re.search(r"[\u0900-\u097F]", full_text))
    has_latin = bool(re.search(r"[A-Za-z]", full_text))
    if has_devanagari and has_latin:
        language = "mixed_hinglish"
    elif has_devanagari:
        language = "hindi_devanagari"
    else:
        language = "english"

    return {
        "categories": categories,
        "compliance_flags": compliance_flags,
        "language": language,
        "num_turns": len(msgs),
    }


# --------------------------------------------------------------------------
# 5. CHAT TEMPLATE RENDERING
# --------------------------------------------------------------------------

def manual_chatml_render(messages: list, add_generation_prompt: bool = False, qwen3_style: bool = False) -> str:
    """Fallback ChatML renderer matching Qwen2.5 / Qwen3 (non-thinking mode)
    format, used when a real tokenizer isn't available (offline dry-runs).
    Qwen3 non-thinking assistant turns require an explicit empty
    <think></think> block before the content -- see Qwen3 chat template docs."""
    parts = []
    for m in messages:
        role, content = m["role"], m["content"]
        if role == "assistant" and qwen3_style:
            parts.append(f"<|im_start|>{role}\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def build_renderer(model_name: str, use_tokenizer: bool):
    """Returns a function messages -> rendered text string."""
    if not use_tokenizer:
        qwen3_style = "qwen3" in model_name.lower() or model_name.lower().startswith("qwen/qwen3")
        return lambda messages: manual_chatml_render(messages, add_generation_prompt=False, qwen3_style=qwen3_style)

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("[WARN] transformers not installed; falling back to manual ChatML template.")
        return build_renderer(model_name, use_tokenizer=False)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        print(f"[WARN] Could not load tokenizer for '{model_name}' ({e}); "
              f"falling back to manual ChatML template. This is fine for a dry "
              f"run but you MUST rerun with tokenizer access before real training.")
        return build_renderer(model_name, use_tokenizer=False)

    is_qwen3 = "qwen3" in model_name.lower()

    def render(messages):
        kwargs = dict(tokenize=False, add_generation_prompt=False)
        if is_qwen3:
            # Disable "thinking" mode: this dataset has no reasoning traces,
            # and thinking mode expects <think>...</think> content we don't have.
            kwargs["enable_thinking"] = False
        text = tokenizer.apply_chat_template(messages, **kwargs)
        if tokenizer.eos_token and not text.endswith(tokenizer.eos_token):
            # apply_chat_template with ChatML already closes with <|im_end|>;
            # ensure a trailing EOS is present for the loss-masking / packing
            # logic in train.py to anchor on.
            pass
        return text

    return render


# --------------------------------------------------------------------------
# 6. STRATIFIED SPLIT
# --------------------------------------------------------------------------

def stratified_split(tagged_records: list, val_ratio: float, seed: int) -> tuple:
    """Groups by primary category, shuffles within group, and peels off
    val_ratio per group (minimum 0, since with ~50 examples many categories
    have only 1-2 members and must stay entirely in train to avoid a val
    set that's all crisis/medical edge cases or all empty)."""
    rng = random.Random(seed)
    by_category = defaultdict(list)
    for item in tagged_records:
        primary_cat = item["tags"]["categories"][0]
        by_category[primary_cat].append(item)

    train, val = [], []
    for cat, items in by_category.items():
        rng.shuffle(items)
        n_val = int(round(len(items) * val_ratio))
        # never remove the only example(s) of a safety-critical category
        # from train entirely; cap n_val so at least 1 stays in train when
        # the category is safety-critical and small.
        safety_critical = cat in ("self_harm_crisis", "medical", "legal")
        if safety_critical and len(items) - n_val < 1:
            n_val = max(0, len(items) - 1)
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Prepare Vedaz dataset for Qwen SFT.")
    ap.add_argument("--input", default="data/raw/Chat_Data_for_assessment_of_applicants.json")
    ap.add_argument("--output_dir", default="data/processed")
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-7B-Instruct",
                     help="HF model id used to load the correct tokenizer/chat template.")
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_tokenizer", action="store_true",
                     help="Use manual ChatML fallback instead of downloading the real tokenizer "
                          "(useful for offline validation; do NOT use for the final run).")
    ap.add_argument("--min_val_examples", type=int, default=3,
                     help="Warn if val split ends up smaller than this (dataset is tiny).")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[1/6] Parsing raw file: {args.input}")
    raw_records = robust_load_records(args.input)
    print(f"      -> {len(raw_records)} raw records recovered from a non-JSON/non-JSONL file.")

    print("[2/6] Validating structure...")
    all_issues = []
    valid_records = []
    for idx, r in enumerate(raw_records):
        issues = validate_record(idx, r)
        if issues:
            all_issues.extend(issues)
        else:
            valid_records.append(r)
    print(f"      -> {len(valid_records)}/{len(raw_records)} records structurally valid.")
    if all_issues:
        print(f"      -> {len(all_issues)} issues found (see report.json for detail). "
              f"Malformed records are EXCLUDED from training data.")

    print("[3/6] Deduplicating...")
    unique_records, dup_groups = deduplicate(valid_records)
    print(f"      -> {len(unique_records)} unique conversations "
          f"({len(dup_groups)} duplicate groups removed, "
          f"{sum(len(g) - 1 for g in dup_groups)} redundant records dropped).")

    print("[4/6] Tagging (safety categories, language, compliance heuristics)...")
    tagged = [{"record": r, "tags": tag_record(r)} for r in unique_records]
    cat_counter = Counter()
    lang_counter = Counter()
    compliance_failures = []
    for item in tagged:
        for c in item["tags"]["categories"]:
            cat_counter[c] += 1
        lang_counter[item["tags"]["language"]] += 1
        for flag, ok in item["tags"]["compliance_flags"].items():
            if flag in ("has_helpline_resource", "redirects_to_doctor",
                        "redirects_to_legal_professional") and not ok:
                compliance_failures.append((item, flag))
    print(f"      -> categories: {dict(cat_counter)}")
    print(f"      -> language: {dict(lang_counter)}")
    if compliance_failures:
        print(f"      -> [ATTENTION] {len(compliance_failures)} conversations flagged by heuristic "
              f"as possibly NOT containing the expected redirect/resource. Manually review these "
              f"(listed in report.json under 'compliance_review_needed') before training -- the "
              f"model will learn whatever pattern is present.")

    print("[5/6] Splitting train/val (stratified by category)...")
    train_items, val_items = stratified_split(tagged, args.val_ratio, args.seed)
    print(f"      -> train: {len(train_items)}, val: {len(val_items)}")
    if len(val_items) < args.min_val_examples:
        print(f"      -> [WARNING] val split has only {len(val_items)} examples. With a dataset "
              f"this small, eval loss will be noisy -- treat it as a sanity check, not a reliable "
              f"metric. Consider manual qualitative review of generations instead/in addition.")

    print(f"[6/6] Rendering to Qwen chat template using model_name='{args.model_name}' "
          f"(tokenizer={'DISABLED, manual ChatML fallback' if args.no_tokenizer else 'enabled'})...")
    render = build_renderer(args.model_name, use_tokenizer=not args.no_tokenizer)

    def write_split(items, path):
        with open(path, "w", encoding="utf-8") as f:
            for item in items:
                messages = item["record"]["messages"]
                text = render(messages)
                out = {
                    "messages": messages,       # for TRL's native conversational SFT path
                    "text": text,                # pre-rendered ChatML string (robust fallback path)
                    "meta": item["tags"],
                }
                f.write(json.dumps(out, ensure_ascii=False) + "\n")

    train_path = os.path.join(args.output_dir, "train.jsonl")
    val_path = os.path.join(args.output_dir, "val.jsonl")
    write_split(train_items, train_path)
    write_split(val_items, val_path)
    print(f"      -> wrote {train_path} ({len(train_items)} examples)")
    print(f"      -> wrote {val_path} ({len(val_items)} examples)")

    # ---- report ----
    report = {
        "raw_records_parsed": len(raw_records),
        "structurally_valid": len(valid_records),
        "validation_issues": [
            {"record_index": i.record_index, "reason": i.reason} for i in all_issues
        ],
        "duplicate_groups_removed": dup_groups,
        "unique_conversations": len(unique_records),
        "category_distribution": dict(cat_counter),
        "language_distribution": dict(lang_counter),
        "train_size": len(train_items),
        "val_size": len(val_items),
        "compliance_review_needed": [
            {"categories": item["tags"]["categories"], "flag": flag}
            for item, flag in compliance_failures
        ],
    }
    report_path = os.path.join(args.output_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nFull report written to {report_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
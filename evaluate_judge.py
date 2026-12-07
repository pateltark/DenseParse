"""
LLM-as-a-judge evaluation for DocuRAG-Copilot.

Input:
  A JSON list produced by run_eval.py. Each record should contain:
    id, question, ground_truth_answer, expected_contexts,
    generated_answer, retrieved_chunks

Optional:
  --golden questions.json
  If supplied, golden fields are loaded from the golden dataset and merged
  with generated answers/retrieved chunks using the record "id".

Works with OpenAI and OpenAI-compatible providers (e.g. Groq or local servers).

Install:
  pip install openai python-dotenv

PowerShell example:
  $env:OPENAI_API_KEY="your-api-key"
  python evaluate_judge.py --input eval_results_20261207_143336.json `
      --model gpt-4o-mini

Groq example (.env):
  GROQ_API_KEY=your-groq-api-key
  JUDGE_PROVIDER=groq
  JUDGE_MODEL=openai/gpt-oss-120b
  python evaluate_judge.py --input rag_judge_input_combined.json

Local OpenAI-compatible server example:
  python evaluate_judge.py --input eval_results.json --base-url http://localhost:8000/v1 `
      --api-key local --model your-model-name
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv

# Load variables from the project .env file (if present).
load_dotenv()


ABSTENTION_PHRASES = (
    "not enough information",
    "does not contain enough information",
    "cannot be determined",
    "can't be determined",
    "not provided",
    "not specified",
    "unable to answer",
    "cannot answer",
    "can't answer",
    "insufficient information",
    "not available in the document",
)


JUDGE_SYSTEM_PROMPT = """
You are a strict, impartial evaluator of a Retrieval-Augmented Generation (RAG) system.
Evaluate only the supplied question, reference answer, expected evidence, retrieved
contexts, and generated answer. Do not use outside knowledge to fill gaps.

Return ONLY valid JSON. Scores must be numbers from 0.0 to 1.0, where:
0.0 = completely poor, 0.5 = partially correct, 1.0 = fully correct.

Metric definitions:
1. faithfulness:
   How much of the generated answer is supported by the RETRIEVED CONTEXTS?
   Penalize unsupported factual claims, invented details, and contradictions.
   If the question is unanswerable and the answer correctly abstains without
   making factual claims, faithfulness can be 1.0.
2. answer_correctness:
   Compare the generated answer with the GOLD REFERENCE ANSWER.
   Accept semantically equivalent wording. Penalize missing key facts and wrong
   numbers, dates, names, or relationships.
   For an unanswerable question, a clear and correct abstention is correct.
3. answer_relevancy:
   Does the generated answer directly answer the question without irrelevant
   content? A correct abstention is relevant when the question is unanswerable.
4. context_precision:
   Are the retrieved chunks relevant to answering this question? Consider the
   retrieved contexts as a ranked set. High score means most retrieved material
   is useful evidence; irrelevant chunks reduce the score.
5. context_recall:
   Do the retrieved contexts contain the information needed to support the
   reference answer / expected evidence? A high score requires the evidence to
   be present, not merely topically related.
   If expected_contexts is empty because the golden question is explicitly
   unanswerable, return null for context_recall.
6. answerable_from_context:
   true if the retrieved contexts contain enough evidence to answer the question;
   false otherwise; null if genuinely unclear.
7. abstention_correct:
   For an unanswerable golden question, true if the answer clearly says the
   supplied document/context does not provide enough information, false if it
   invents or asserts an answer. For answerable questions, return null.

Important:
- The generated answer may be factually true from general knowledge but still
  unfaithful if the retrieved contexts do not support it.
- Do not reward an answer for using information absent from the retrieved contexts.
- Empty retrieved contexts must not receive high context precision or recall.
- Do not treat an answer as correct just because it sounds plausible.
- expected_contexts are reference evidence snippets, not necessarily verbatim
  copies of retrieved chunks. Judge semantic evidence coverage.
"""


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def as_records(data: Any, source_name: str) -> list[dict]:
    """Accept either a JSON list or a dict containing a list of records."""
    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = None
        for key in ("results", "data", "records", "questions", "items"):
            if isinstance(data.get(key), list):
                records = data[key]
                break
        if records is None:
            raise ValueError(
                f"{source_name} must be a JSON list or contain a list under "
                "'results', 'data', 'records', 'questions', or 'items'."
            )
    else:
        raise ValueError(f"{source_name} must contain a JSON list.")

    if not all(isinstance(x, dict) for x in records):
        raise ValueError(f"{source_name} contains a non-object record.")
    return records


def merge_golden_and_results(
    result_records: list[dict], golden_records: list[dict] | None
) -> list[dict]:
    """
    Results are the primary records because they contain generated answers and
    retrieved chunks. If a separate golden file is supplied, its ground truth
    fields override same-named fields in the result record.
    """
    if not golden_records:
        return result_records

    golden_by_key = {}
    golden_by_id = defaultdict(list)
    for item in golden_records:
        if item.get("id") is not None:
            qid = str(item["id"])
            doc = str(item.get("doc_field") or "")
            golden_by_key[(qid, doc)] = item
            golden_by_id[qid].append(item)

    merged = []
    missing_golden = []
    for result in result_records:
        qid = str(result.get("id", ""))
        doc = str(result.get("doc_field") or "")
        golden = golden_by_key.get((qid, doc))
        if golden is None and len(golden_by_id.get(qid, [])) == 1:
            golden = golden_by_id[qid][0]
        if golden is None:
            missing_golden.append(qid)
            merged.append(result)
            continue
        row = dict(result)
        for key in (
            "question",
            "ground_truth_answer",
            "expected_contexts",
            "query_type",
            "doc_field",
            "filenames",
            "document_ids",
            "mode",
        ):
            if key in golden:
                row[key] = golden[key]
        merged.append(row)

    if missing_golden:
        print(
            f"WARNING: {len(missing_golden)} result row(s) had no matching "
            f"golden id. Example ids: {missing_golden[:5]}"
        )
    return merged


def extract_contexts(record: dict) -> list[str]:
    chunks = record.get("retrieved_chunks") or record.get("contexts") or []
    contexts = []
    for chunk in chunks:
        if isinstance(chunk, str):
            content = chunk
        elif isinstance(chunk, dict):
            content = (
                chunk.get("content")
                or chunk.get("text")
                or chunk.get("page_content")
                or ""
            )
        else:
            content = ""
        if content and str(content).strip():
            contexts.append(str(content).strip())
    return contexts


def is_unanswerable(record: dict) -> bool:
    query_type = str(record.get("query_type", "")).lower()
    if query_type == "unanswerable":
        return True

    expected = record.get("expected_contexts")
    if expected == []:
        reference = str(record.get("ground_truth_answer", "")).lower()
        return any(p in reference for p in ABSTENTION_PHRASES)
    return False


def make_user_prompt(record: dict, contexts: list[str]) -> str:
    payload = {
        "question": record.get("question", ""),
        "gold_reference_answer": record.get("ground_truth_answer", ""),
        "expected_contexts": record.get("expected_contexts") or [],
        "retrieved_contexts_ranked": contexts,
        "generated_answer": record.get("generated_answer", ""),
        "gold_question_type": record.get("query_type", ""),
        "gold_question_is_unanswerable": is_unanswerable(record),
    }
    return (
        "Evaluate this RAG result using the system instructions. "
        "Return JSON with exactly these keys: faithfulness, answer_correctness, "
        "answer_relevancy, context_precision, context_recall, "
        "answerable_from_context, abstention_correct, unsupported_claims, "
        "reasoning, confidence.\n\n"
        "For the five numeric metrics use 0.0 to 1.0. Use null for context_recall "
        "on unanswerable questions and null for abstention_correct on answerable "
        "questions. unsupported_claims must be a JSON array of short strings. "
        "reasoning must briefly explain the scores. confidence must be 0.0 to 1.0.\n\n"
        "DATA:\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def clamp_score(value: Any, field: str) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Judge returned a non-numeric {field}: {value!r}")
    return max(0.0, min(1.0, number))


def parse_judge_json(content: str) -> dict:
    content = content.strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # Some compatible endpoints wrap JSON in Markdown fences.
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge did not return valid JSON: {content[:500]}")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Judge JSON response must be an object.")
    return parsed


def evaluate_one(
    client: OpenAI,
    model: str,
    record: dict,
    max_retries: int = 3,
    temperature: float = 0.0,
) -> dict:
    contexts = extract_contexts(record)
    question = str(record.get("question") or "")
    answer = str(record.get("generated_answer") or "")
    reference = str(record.get("ground_truth_answer") or "")

    if not question:
        raise ValueError("Record is missing 'question'.")
    if not answer:
        raise ValueError("Record is missing 'generated_answer'.")
    if not reference:
        raise ValueError("Record is missing 'ground_truth_answer'.")

    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": make_user_prompt(record, contexts)},
                ],
            )
            content = response.choices[0].message.content or "{}"
            judged = parse_judge_json(content)

            score_fields = (
                "faithfulness",
                "answer_correctness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
                "confidence",
            )
            result = {
                field: clamp_score(judged.get(field), field)
                for field in score_fields
            }
            result["answerable_from_context"] = judged.get(
                "answerable_from_context"
            )
            result["abstention_correct"] = judged.get("abstention_correct")
            result["unsupported_claims"] = judged.get("unsupported_claims") or []
            result["judge_reasoning"] = str(judged.get("reasoning") or "")
            result["judge_error"] = None
            return result

        except Exception as exc:
            last_error = exc
            # Authentication/permission errors will not succeed on retry.
            status_code = getattr(exc, "status_code", None)
            if status_code in (400, 401, 403, 404):
                raise RuntimeError(
                    f"Non-retryable API error (HTTP {status_code}): {exc}"
                ) from exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"Judge failed after {max_retries} attempts: {last_error}")


METRICS = (
    "faithfulness",
    "answer_correctness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def average(values: list[Any]) -> float | None:
    valid = [float(v) for v in values if isinstance(v, (int, float))]
    return round(mean(valid), 4) if valid else None


def summarize(rows: list[dict]) -> dict:
    def group_summary(group: list[dict]) -> dict:
        return {
            metric: average([r.get(metric) for r in group])
            for metric in METRICS
        } | {
            "question_count": len(group),
            "judge_error_count": sum(bool(r.get("judge_error")) for r in group),
        }

    by_document = defaultdict(list)
    by_type = defaultdict(list)
    for row in rows:
        by_document[str(row.get("doc_field") or "unknown")].append(row)
        by_type[str(row.get("query_type") or "unknown")].append(row)

    unanswerable = [r for r in rows if is_unanswerable(r)]
    answerable = [r for r in rows if not is_unanswerable(r)]
    abstention_values = [
        1.0 if r.get("abstention_correct") is True else
        0.0 if r.get("abstention_correct") is False else None
        for r in unanswerable
    ]

    return {
        "overall": group_summary(rows),
        "by_document": {
            key: group_summary(value) for key, value in sorted(by_document.items())
        },
        "by_query_type": {
            key: group_summary(value) for key, value in sorted(by_type.items())
        },
        "unanswerable": {
            "question_count": len(unanswerable),
            "abstention_accuracy": average(abstention_values),
            "false_answer_count": sum(
                r.get("abstention_correct") is False for r in unanswerable
            ),
        },
        "answerable": {
            "question_count": len(answerable),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate RAG outputs using an LLM judge."
    )
    parser.add_argument("--input", required=True, help="run_eval.py output JSON")
    parser.add_argument(
        "--golden",
        default=None,
        help="Optional separate golden questions JSON; matched by id",
    )
    parser.add_argument(
        "--model", default=os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "groq", "custom"),
        default=os.getenv("JUDGE_PROVIDER", "groq"),
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", default="judge_results")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    # Groq and OpenAI use different environment-variable names.
    if args.provider == "groq":
        api_key = (
            args.api_key
            or os.getenv("GROQ_API_KEY")
            or os.getenv("OPENAI_API_KEY")  # backwards-compatible fallback
        )
    else:
        api_key = args.api_key or os.getenv("OPENAI_API_KEY")

    if not api_key:
        expected = "GROQ_API_KEY" if args.provider == "groq" else "OPENAI_API_KEY"
        parser.error(f"API key missing. Set {expected} in .env or pass --api-key.")

    base_url = args.base_url
    if args.provider == "groq" and not base_url:
        base_url = "https://api.groq.com/openai/v1"

    client = OpenAI(api_key=api_key, base_url=base_url)

    result_records = as_records(load_json(args.input), args.input)
    golden_records = (
        as_records(load_json(args.golden), args.golden) if args.golden else None
    )
    records = merge_golden_and_results(result_records, golden_records)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"judge_results_{timestamp}.json"
    summary_path = output_dir / f"judge_summary_{timestamp}.json"

    judged_rows = []
    total = len(records)

    print(f"Loaded {total} evaluation records.")
    print(f"Judge model: {args.model}")
    print("Starting LLM-as-a-judge evaluation...\n")

    for index, record in enumerate(records, start=1):
        qid = record.get("id", f"row_{index}")
        print(f"[{index}/{total}] Evaluating {qid} ...", end=" ")

        row = dict(record)
        try:
            scores = evaluate_one(
                client=client,
                model=args.model,
                record=record,
                max_retries=args.max_retries,
                temperature=args.temperature,
            )
            row.update(scores)
            print(
                "OK | "
                f"faithfulness={scores['faithfulness']} | "
                f"correctness={scores['answer_correctness']}"
            )
        except Exception as exc:
            row.update({
                metric: None for metric in METRICS
            })
            row.update({
                "confidence": None,
                "answerable_from_context": None,
                "abstention_correct": None,
                "unsupported_claims": [],
                "judge_reasoning": "",
                "judge_error": str(exc),
            })
            print(f"FAILED: {exc}")

        judged_rows.append(row)

        # Save progress after each record so an interruption does not lose all work.
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(judged_rows, f, ensure_ascii=False, indent=2)

    summary = {
        "created_at": datetime.now().isoformat(),
        "input_file": args.input,
        "golden_file": args.golden,
        "judge_model": args.model,
        "provider": args.provider,
        "total_records": total,
        "summary": summarize(judged_rows),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nEvaluation complete.")
    print(f"Per-question results: {output_path}")
    print(f"Summary:              {summary_path}")
    print("\nOverall scores:")
    for metric, score in summary["summary"]["overall"].items():
        if metric in METRICS:
            print(f"  {metric:20s}: {score}")
    print(
        "  abstention_accuracy : "
        f"{summary['summary']['unanswerable']['abstention_accuracy']}"
    )


if __name__ == "__main__":
    main()

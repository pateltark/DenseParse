import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)


def build_judge_models():
    """
    Use a deterministic (temperature=0) judge LLM and embeddings model
    so scores stay consistent across runs.
    """
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    judge_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))
    return judge_llm, judge_embeddings


def records_to_ragas_dataset(records: list[dict[str, Any]]) -> EvaluationDataset:
    samples: list[SingleTurnSample] = []
    for r in records:
        if r.get("error"):
            continue

        retrieved_contexts = [
            ch.get("content", "")
            for ch in r.get("retrieved_chunks", [])
            if ch.get("content")
        ]
        # Fallback to expected_contexts if retrieved_chunks were empty
        if not retrieved_contexts and r.get("expected_contexts"):
            retrieved_contexts = list(r["expected_contexts"])

        samples.append(
            SingleTurnSample(
                user_input=r.get("question", ""),
                response=r.get("generated_answer", ""),
                retrieved_contexts=retrieved_contexts,
                reference=r.get("ground_truth_answer", ""),
                reference_contexts=r.get("expected_contexts") or None,
            )
        )
    return EvaluationDataset(samples=samples)


def run_ragas_evaluation(eval_results_path: str) -> None:
    path = Path(eval_results_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation results file not found: {path.resolve()}")

    records: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    valid_records = [r for r in records if not r.get("error")]
    dataset = records_to_ragas_dataset(valid_records)

    judge_llm, judge_embeddings = build_judge_models()
    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ContextPrecision(llm=judge_llm),
        ContextRecall(llm=judge_llm),
    ]

    ragas_result = evaluate(dataset=dataset, metrics=metrics)
    scores_df = ragas_result.to_pandas()

    # Align metadata from valid_records so we can slice by document and query_type
    meta_rows = []
    for r in valid_records:
        meta_rows.append({
            "id": r.get("id", ""),
            "doc_field": r.get("doc_field", "unknown"),
            "query_type": r.get("query_type", "unknown"),
            "latency_ms": r.get("latency_ms", 0.0),
        })
    meta_df = pd.DataFrame(meta_rows).reset_index(drop=True)
    combined_df = pd.concat([meta_df, scores_df.reset_index(drop=True)], axis=1)

    metric_cols = [c for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"] if c in combined_df.columns]

    print("\n=== OVERALL RAGAS SUMMARY ===")
    print(f"Total records: {len(records)} | Valid (no error): {len(valid_records)} | Errors: {len(records) - len(valid_records)}")
    if metric_cols:
        print(combined_df[metric_cols].mean(numeric_only=True).round(4))
    if "latency_ms" in combined_df.columns:
        print(f"Latency p50 (ms): {combined_df['latency_ms'].median():.1f} | p95 (ms): {combined_df['latency_ms'].quantile(0.95):.1f}")

    if "doc_field" in combined_df.columns and metric_cols:
        print("\n=== BY DOCUMENT (doc_field) ===")
        print(combined_df.groupby("doc_field")[metric_cols].mean(numeric_only=True).round(4))

    if "query_type" in combined_df.columns and metric_cols:
        print("\n=== BY QUERY TYPE (query_type) ===")
        print(combined_df.groupby("query_type")[metric_cols].mean(numeric_only=True).round(4))

    out_csv = path.with_name(f"{path.stem}_ragas_scores.csv")
    combined_df.to_csv(out_csv, index=False)
    print(f"\n[DONE] Saved per-question Ragas scores to {out_csv.resolve()}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "eval_results.json"
    run_ragas_evaluation(target)
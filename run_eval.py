import asyncio
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from rag.db import get_user_documents, related_chunks_per_doc, related_sec_chunks
from agent.llm_agent import (
    generate_answer,
    select_top_chunks,
    select_top_chunks_per_group,
)

USER_ID = "ec4e923b-da53-4814-9a56-b4b1a941146e"
TOP_K = 20


def build_filename_map(user_id: str) -> dict[str, str]:
    """Return {filename: document_id} for this user's uploaded PDFs."""
    documents = get_user_documents(user_id)
    return {
        str(doc["filename"]): str(doc["id"])
        for doc in documents
        if doc.get("filename") and doc.get("id")
    }


def resolve_document_ids(item: dict[str, Any], filename_map: dict[str, str]) -> list[str]:
    """Prefer explicit IDs; otherwise resolve IDs from filenames."""
    document_ids = [str(value) for value in item.get("document_ids", [])]
    if document_ids:
        return document_ids

    filenames = item.get("filenames", [])
    if isinstance(filenames, str):
        filenames = [filenames]

    for filename in filenames:
        doc_id = filename_map.get(filename)
        if doc_id and doc_id not in document_ids:
            document_ids.append(doc_id)
    return document_ids


def resolve_output_path(output_file: str, append: bool = False) -> Path:
    path = Path(output_file)
    if append:
        return path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return path.with_name(f"{path.stem}_{timestamp}{path.suffix or '.json'}")


def load_existing_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def serialize_doc_chunk(chunk: tuple, rank: int) -> dict[str, Any]:
    """DB row: (content, document_id, filename, page, distance, rrf_score)."""
    return {
        "rank": rank,
        "document_id": str(chunk[1]) if len(chunk) > 1 else None,
        "source": chunk[2] if len(chunk) > 2 else None,
        "page_number": chunk[3] if len(chunk) > 3 else None,
        "distance": float(chunk[4]) if len(chunk) > 4 and chunk[4] is not None else None,
        "rrf_score": float(chunk[5]) if len(chunk) > 5 and chunk[5] is not None else None,
        "content": chunk[0] if chunk else "",
    }


def serialize_sec_chunk(chunk: tuple, rank: int) -> dict[str, Any]:
    """SEC DB row: (content, ticker, form_type, filename, distance)."""
    return {
        "rank": rank,
        "ticker": chunk[1] if len(chunk) > 1 else None,
        "form_type": chunk[2] if len(chunk) > 2 else None,
        "source": chunk[3] if len(chunk) > 3 else None,
        "distance": float(chunk[4]) if len(chunk) > 4 and chunk[4] is not None else None,
        # related_sec_chunks currently omits rrf_score from its returned tuple.
        "rrf_score": None,
        "content": chunk[0] if chunk else "",
    }


def retrieve_doc_chunks(question: str, user_id: str, document_ids: list[str]):
    grouped = related_chunks_per_doc(
        user_id=user_id,
        question=question,
        document_ids=document_ids,
        k_per_doc=10,
    )
    grouped = [group for group in grouped if group]

    if len(grouped) > 1:
        # Preserve representation from each selected document.
        top_chunks = select_top_chunks_per_group(
            grouped, per_group_k=4, overall_cap=TOP_K
        )
    else:
        top_chunks = select_top_chunks(grouped, top_k=TOP_K)

    serialized = [
        serialize_doc_chunk(chunk, rank)
        for rank, chunk in enumerate(top_chunks, start=1)
    ]
    return top_chunks, serialized


def retrieve_sec_chunks(question: str, document_ids: list[str]):
    """SEC retrieval is per-document; the DB function accepts one integer ID."""
    if not document_ids:
        raise ValueError("SEC mode requires numeric SEC document IDs in 'document_ids'.")

    # Keep the per-document result lists bounded and avoid sorting by distance:
    # the SQL query already returns rows in descending RRF-score order.
    k_per_document = max(1, TOP_K // len(document_ids))
    selected = []

    for document_id in document_ids:
        try:
            sec_id = int(document_id)
        except (TypeError, ValueError):
            raise ValueError(f"SEC document_id must be an integer; got {document_id!r}")

        selected.extend(
            related_sec_chunks(
                document_id=sec_id,
                question=question,
                k=k_per_document,
            )
        )

    selected = selected[:TOP_K]
    serialized = [
        serialize_sec_chunk(chunk, rank)
        for rank, chunk in enumerate(selected, start=1)
    ]
    return selected, serialized


def evaluate_single_question(
    item: dict[str, Any], user_id: str, filename_map: dict[str, str]
) -> dict[str, Any]:
    question_id = item.get("id", "unknown")
    question = item["question"]
    mode = item.get("mode", "doc").lower()
    filenames = item.get("filenames", [])
    document_ids = resolve_document_ids(item, filename_map)

    start_time = time.perf_counter()
    retrieved_chunks: list[dict[str, Any]] = []
    answer = ""
    error = None

    try:
        if not document_ids:
            raise ValueError(
                "No document IDs resolved. Check 'filenames' or 'document_ids' in questions.json."
            )

        if mode == "doc":
            top_chunks, retrieved_chunks = retrieve_doc_chunks(
                question, user_id, document_ids
            )
        elif mode == "sec":
            top_chunks, retrieved_chunks = retrieve_sec_chunks(question, document_ids)
        else:
            raise ValueError(f"Unsupported mode {mode!r}; expected 'doc' or 'sec'.")

        # generate_answer is synchronous and its parameter is context_chunks.
        answer = generate_answer(
            question=question,
            context_chunks=top_chunks,
            user_id=user_id,
            mode=mode,
        )

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    return {
        "id": question_id,
        "run_timestamp": datetime.now().isoformat(),
        "mode": mode,
        "doc_field": item.get("doc_field", ""),
        "query_type": item.get("query_type", ""),
        "filenames": filenames,
        "document_ids": document_ids,
        "question": question,
        "ground_truth_answer": item.get("ground_truth_answer", ""),
        "expected_contexts": item.get("expected_contexts", []),
        "generated_answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "num_chunks_retrieved": len(retrieved_chunks),
        "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
        "error": error,
    }


async def run_batch_eval_async(
    questions_file: str = "questions.json",
    output_file: str = "eval_results.json",
    user_id: str = USER_ID,
    delay_seconds: float = 2.0,
    append: bool = False,
) -> list[dict[str, Any]]:
    questions_path = Path(questions_file)
    if not questions_path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_path.resolve()}")

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list):
        raise ValueError("questions.json must contain a JSON list.")

    output_path = resolve_output_path(output_file, append=append)
    results = load_existing_results(output_path) if append else []
    filename_map = build_filename_map(user_id)

    print(f"[INFO] Loaded {len(questions)} questions | user_id={user_id}")
    print(f"[INFO] Saving results to: {output_path.resolve()}")

    for index, item in enumerate(questions, start=1):
        print(
            f"[{index}/{len(questions)}] Running {item.get('id', index)}: "
            f"{item['question'][:70]}..."
        )

        # DB access and LLM generation are synchronous; run them off the event loop.
        record = await asyncio.to_thread(
            evaluate_single_question, item, user_id, filename_map
        )
        results.append(record)

        # Incremental save protects completed records if a later question fails.
        output_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if index < len(questions) and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)

    print(f"[DONE] Saved {len(results)} records to {output_path.resolve()}")
    return results


def run_batch_eval(
    questions_file: str = "questions.json",
    output_file: str = "eval_results.json",
    user_id: str = USER_ID,
    delay_seconds: float = 2.0,
    append: bool = False,
) -> list[dict[str, Any]]:
    return asyncio.run(
        run_batch_eval_async(
            questions_file=questions_file,
            output_file=output_file,
            user_id=user_id,
            delay_seconds=delay_seconds,
            append=append,
        )
    )


if __name__ == "__main__":
    run_batch_eval(
        questions_file="questions.json",
        output_file="eval_results.json",
        user_id=USER_ID,
        delay_seconds=2.0,
        append=False,
    )

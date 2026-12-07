import json
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator


def build_judge_models():
    """
    Swap in your preferred LangChain chat & embedding models here
    (e.g., ChatOpenAI / OpenAIEmbeddings or local ChatOllama / OllamaEmbeddings).
    """
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))
    return llm, embeddings


def fetch_chunks_from_db(user_id: str, document_id: str) -> list[Document]:
    """
    Fetch stored chunks for a single document from your database and wrap them
    as LangChain Document objects. Adjust the query/import to match your schema.
    """
    # Example using your existing rag.db module if you have a chunk-fetching helper:
    # rows = get_document_chunks(user_id=user_id, document_id=document_id)
    raise NotImplementedError(
        "Connect fetch_chunks_from_db() to your PostgreSQL chunks table for "
        f"user_id={user_id}, document_id={document_id}"
    )


def generate_doc_testset(
    docs: list[Document],
    doc_field: str,
    filename: str,
    document_id: str,
    testset_size: int = 16,
    start_index: int = 1,
) -> list[dict[str, Any]]:
    """
    Generate synthetic single-hop and multi-hop test items for one document
    and map them into your questions.json schema.
    """
    llm, embeddings = build_judge_models()
    generator = TestsetGenerator(llm=llm, embedding_model=embeddings)
    testset = generator.generate_with_langchain_docs(docs, testset_size=testset_size)
    df = testset.to_pandas()

    items: list[dict[str, Any]] = []
    for offset, row in enumerate(df.to_dict(orient="records")):
        q_num = start_index + offset
        synth_name = str(row.get("synthesizer_name", "")).lower()
        query_type = "multi_hop" if "multi_hop" in synth_name else "single_hop"

        contexts = row.get("reference_contexts") or []
        if not isinstance(contexts, list):
            contexts = [str(contexts)]

        items.append({
            "id": f"q_{q_num:03d}",
            "mode": "doc",
            "doc_field": doc_field,
            "query_type": query_type,
            "filenames": [filename],
            "document_ids": [document_id],
            "question": str(row.get("user_input", "")).strip(),
            "ground_truth_answer": str(row.get("reference", "")).strip(),
            "expected_contexts": contexts,
        })
    return items


def build_unanswerable_items(
    source_items: list[dict[str, Any]],
    target_doc_meta: dict[str, str],
    count: int = 4,
    start_index: int = 1,
) -> list[dict[str, Any]]:
    """
    Create out-of-scope / unanswerable questions for target_doc_meta by reusing
    questions grounded in another document.
    """
    unanswerable: list[dict[str, Any]] = []
    for idx, src in enumerate(source_items[:count]):
        q_num = start_index + idx
        unanswerable.append({
            "id": f"q_{q_num:03d}",
            "mode": "doc",
            "doc_field": target_doc_meta["doc_field"],
            "query_type": "unanswerable",
            "filenames": [target_doc_meta["filename"]],
            "document_ids": [target_doc_meta["document_id"]],
            "question": src["question"],
            "ground_truth_answer": (
                "The provided document context does not contain enough information to answer this question."
            ),
            "expected_contexts": [],
        })
    return unanswerable


def main():
    user_id = "ec4e923b-da53-4814-9a56-b4b1a941146e"
    doc_specs = [
        {
            "doc_field": "apple_10k_2025",
            "filename": "_10-K-2025-As-Filed_removed.pdf",
            "document_id": "fa40099a-c13c-4f7f-a8fb-e94bce04753f",
            "answerable_count": 16,
            "unanswerable_count": 4,
        },
        {
            "doc_field": "activation_functions_survey",
            "filename": "2109.14545v3.pdf",
            "document_id": "9461b8db-2466-41c6-9a0e-ccd6aff90a02",
            "answerable_count": 16,
            "unanswerable_count": 4,
        },
    ]

    all_items: list[dict[str, Any]] = []
    doc_answerable_pool: dict[str, list[dict[str, Any]]] = {}
    next_id = 1

    # 1. Generate grounded single-hop & multi-hop questions per document
    for spec in doc_specs:
        lc_docs = fetch_chunks_from_db(user_id=user_id, document_id=spec["document_id"])
        generated = generate_doc_testset(
            docs=lc_docs,
            doc_field=spec["doc_field"],
            filename=spec["filename"],
            document_id=spec["document_id"],
            testset_size=spec["answerable_count"],
            start_index=next_id,
        )
        doc_answerable_pool[spec["document_id"]] = generated
        all_items.extend(generated)
        next_id += len(generated)

    # 2. Inject unanswerable questions per document using questions from another document
    for idx, spec in enumerate(doc_specs):
        other_spec = doc_specs[(idx + 1) % len(doc_specs)]
        donor_questions = doc_answerable_pool.get(other_spec["document_id"], [])
        unans = build_unanswerable_items(
            source_items=donor_questions,
            target_doc_meta=spec,
            count=spec["unanswerable_count"],
            start_index=next_id,
        )
        all_items.extend(unans)
        next_id += len(unans)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(f"questions_ragas_{timestamp}.json")
    out_path.write_text(json.dumps(all_items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {len(all_items)} synthetic questions to {out_path.resolve()}")


if __name__ == "__main__":
    main()
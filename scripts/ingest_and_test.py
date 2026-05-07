from __future__ import annotations

from app.rag import rag_service


def main() -> None:
    docs, chunks = rag_service.ingest_directory()
    print(f"Indexed documents: {docs}")
    print(f"Indexed chunks: {chunks}")

    sample_query = "What is the leave policy?"
    retrieval = rag_service.retrieve(sample_query, k=4)
    contexts = retrieval["contexts"]

    print(f"\nTop-{len(contexts)} chunks for query: {sample_query}")
    for i, ctx in enumerate(contexts, start=1):
        preview = (ctx["text"][:180] + "...") if len(ctx["text"]) > 180 else ctx["text"]
        print(f"{i}. {ctx['source']} (page {ctx['page_number']}): {preview}")


if __name__ == "__main__":
    main()

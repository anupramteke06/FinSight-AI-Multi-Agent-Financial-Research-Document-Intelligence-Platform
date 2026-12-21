
from sqlalchemy import select

from database.connection import get_db_session
from database.models import FinancialDocument, DocumentChunk
from rag.embeddings import generate_embeddings


EMBEDDING_DIMENSION = 384


def retrieve_relevant_chunks(
    question,
    top_k=5,
    document_id=None,
    company_id=None,
):
    """
    Retrieve relevant PDF chunks using cosine similarity.

    You can restrict retrieval to:
    - One document using document_id.
    - All documents belonging to one company using company_id.
    - All indexed documents if neither filter is supplied.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if document_id is not None and company_id is not None:
        # Both filters can be used together. The result must satisfy both.
        pass

    query_embeddings = generate_embeddings([question.strip()])

    if not query_embeddings:
        return []

    query_embedding = query_embeddings[0]

    if len(query_embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Query embedding must contain {EMBEDDING_DIMENSION} dimensions."
        )

    distance = DocumentChunk.embedding.cosine_distance(query_embedding)

    statement = (
        select(
            DocumentChunk.content,
            DocumentChunk.chunk_index,
            DocumentChunk.chunk_metadata,
            FinancialDocument.id.label("document_id"),
            FinancialDocument.filename,
            FinancialDocument.company_id,
            distance.label("distance"),
        )
        .join(
            FinancialDocument,
            DocumentChunk.document_id == FinancialDocument.id,
        )
        .where(DocumentChunk.embedding.is_not(None))
    )

    if document_id is not None:
        statement = statement.where(
            FinancialDocument.id == document_id
        )

    if company_id is not None:
        statement = statement.where(
            FinancialDocument.company_id == company_id
        )

    statement = statement.order_by(distance).limit(top_k)

    with get_db_session() as session:
        results = session.execute(statement).all()

        retrieved_chunks = []

        for row in results:
            chunk_metadata = row.chunk_metadata or {}
            distance_value = float(row.distance)

            retrieved_chunks.append({
                "document_id": row.document_id,
                "company_id": row.company_id,
                "filename": row.filename,
                "chunk_index": row.chunk_index,
                "page_number": chunk_metadata.get("page_number"),
                "content": row.content,
                "similarity": round(1 - distance_value, 4),
            })

        return retrieved_chunks

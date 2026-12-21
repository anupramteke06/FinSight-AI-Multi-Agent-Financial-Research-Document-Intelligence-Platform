
from sqlalchemy import select

from database.connection import get_db_session
from database.models import FinancialDocument, DocumentChunk


EMBEDDING_DIMENSION = 384


def save_document(
    filename,
    chunks,
    embeddings,
    file_path=None,
    file_hash=None,
    file_size_bytes=None,
    document_type=None,
    reporting_period=None,
    company_id=None,
    document_metadata=None,
):
    """
    Save document metadata and embedded chunks in PostgreSQL.
    """

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings count do not match."
        )

    for index, embedding in enumerate(embeddings):

        if len(embedding) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Embedding {index} must contain "
                f"{EMBEDDING_DIMENSION} dimensions."
            )

    metadata = dict(document_metadata or {})
    metadata["total_chunks"] = len(chunks)

    with get_db_session() as session:

        document = FinancialDocument(
            filename=filename,
            document_type=document_type,
            reporting_period=reporting_period,
            file_path=file_path,
            file_hash=file_hash,
            file_size_bytes=file_size_bytes,
            company_id=company_id,
            document_metadata=metadata,
        )

        session.add(document)
        session.flush()

        document_id = document.id

        for chunk, embedding in zip(chunks, embeddings):

            document_chunk = DocumentChunk(
                document_id=document_id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                embedding=embedding,
                chunk_metadata=chunk.get("metadata", {}),
            )

            session.add(document_chunk)

        return document_id


def get_document_by_hash(file_hash):
    """
    Find an existing document using its SHA-256 hash.
    """

    with get_db_session() as session:

        document = session.scalar(
            select(FinancialDocument).where(
                FinancialDocument.file_hash == file_hash
            )
        )

        if document is None:
            return None

        return {
            "id": document.id,
            "filename": document.filename,
            "file_path": document.file_path,
            "file_hash": document.file_hash,
            "file_size_bytes": document.file_size_bytes,
        }

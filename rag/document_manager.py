
import hashlib
import os
import re
import uuid

from io import BytesIO
from pathlib import Path

from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError

from database.connection import get_db_session
from database.models import (
    FinancialDocument,
    DocumentChunk,
    Company,
)

from rag.pdf_loader import extract_pdf_pages
from rag.chunker import split_pdf_pages
from rag.embeddings import generate_embeddings
from rag.vector_store import save_document, get_document_by_hash


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MAX_PDF_SIZE = 200 * 1024 * 1024

EMBEDDING_DIMENSION = 384


# ============================================================================
# STORAGE HELPERS
# ============================================================================

def get_storage_directory():
    """Return the permanent PDF storage directory."""

    configured_path = os.getenv(
        "DOCUMENT_STORAGE_DIR",
        "data/documents"
    )

    path = Path(configured_path).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def clean_filename(filename):
    """Remove unsafe path characters from filenames."""

    filename = (filename or "document.pdf").replace("\\", "/")
    filename = filename.split("/")[-1]

    filename = re.sub(
        r"[^A-Za-z0-9._() -]",
        "_",
        filename
    )

    filename = filename.strip(" .")

    return (filename or "document.pdf")[:500]


def get_managed_path(file_path):
    """Only return paths located inside our PDF storage directory."""

    if not file_path:
        return None

    root = get_storage_directory()

    candidate = Path(file_path).expanduser()

    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate

    try:
        resolved = candidate.resolve(strict=False)
        resolved.relative_to(root)

        return resolved

    except (ValueError, OSError):
        return None


def save_original_pdf(filename, pdf_bytes, file_hash):
    """Permanently save the original PDF using an atomic write."""

    storage_directory = get_storage_directory()

    storage_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = clean_filename(filename)

    destination = (
        storage_directory /
        f"{file_hash}_{uuid.uuid4().hex}.pdf"
    )

    temporary = (
        storage_directory /
        f".{uuid.uuid4().hex}.tmp"
    )

    try:
        temporary.write_bytes(pdf_bytes)

        os.replace(
            temporary,
            destination
        )

    finally:
        temporary.unlink(missing_ok=True)

    return destination


# ============================================================================
# COMPANY VALIDATION AND ASSOCIATION
# ============================================================================

def validate_company_id(company_id):
    """
    Check whether the selected company exists.

    Returns an integer company ID or None.
    """

    if company_id is None:
        return None

    try:
        company_id = int(company_id)
    except (TypeError, ValueError):
        raise ValueError("Invalid company ID.")

    with get_db_session() as session:
        company = session.get(Company, company_id)

        if company is None:
            raise ValueError(
                f"Company with ID {company_id} does not exist."
            )

    return company_id


def update_document_details(
    document,
    company_id=None,
    document_type=None,
    reporting_period=None
):
    """
    Update document details without removing existing values.

    A company association is changed only when a company_id is supplied.
    """

    if company_id is not None:
        document.company_id = company_id

    if document_type:
        document.document_type = document_type

    if reporting_period:
        document.reporting_period = reporting_period


def update_existing_document(
    document_id,
    company_id=None,
    document_type=None,
    reporting_period=None,
    file_path=None,
    file_size_bytes=None
):
    """Update an existing document record."""

    with get_db_session() as session:

        document = session.get(
            FinancialDocument,
            document_id
        )

        if document is None:
            raise RuntimeError(
                "Existing document record was not found."
            )

        update_document_details(
            document=document,
            company_id=company_id,
            document_type=document_type,
            reporting_period=reporting_period
        )

        if file_path is not None:
            document.file_path = str(file_path)

        if file_size_bytes is not None:
            document.file_size_bytes = file_size_bytes


# ============================================================================
# LEGACY DOCUMENT SUPPORT
# ============================================================================

def upgrade_legacy_document(
    filename,
    chunks,
    file_hash,
    file_size,
    stored_path,
    document_type,
    reporting_period,
    company_id=None
):
    """
    Upgrade an older document record if its filename and chunks match.

    Existing chunks and embeddings are preserved.
    """

    with get_db_session() as session:

        candidates = session.scalars(
            select(FinancialDocument).where(
                FinancialDocument.filename == filename,
                FinancialDocument.file_hash.is_(None)
            )
        ).all()

        for document in candidates:

            existing_chunks = session.scalars(
                select(DocumentChunk)
                .where(
                    DocumentChunk.document_id == document.id
                )
                .order_by(DocumentChunk.chunk_index)
            ).all()

            if len(existing_chunks) != len(chunks):
                continue

            matching = all(
                old.content == new["content"]
                for old, new in zip(existing_chunks, chunks)
            )

            if not matching:
                continue

            document.file_hash = file_hash
            document.file_size_bytes = file_size
            document.file_path = str(stored_path)

            update_document_details(
                document=document,
                company_id=company_id,
                document_type=document_type,
                reporting_period=reporting_period
            )

            metadata = dict(
                document.document_metadata or {}
            )

            metadata.update({
                "total_chunks": len(chunks),
                "total_pages": len({
                    chunk.get("metadata", {}).get("page_number")
                    for chunk in chunks
                }),
                "storage_backend": "local",
                "sha256": file_hash,
            })

            document.document_metadata = metadata

            return document.id

    return None


# ============================================================================
# PDF UPLOAD AND INDEXING
# ============================================================================

def ingest_pdf(
    filename,
    pdf_bytes,
    document_type="Uploaded PDF",
    reporting_period=None,
    company_id=None
):
    """
    Upload a PDF, detect duplicates, extract text,
    generate embeddings and save it in PostgreSQL.

    The PDF can optionally be associated with a company.
    """

    if not isinstance(pdf_bytes, (bytes, bytearray)):
        raise TypeError("PDF content must be bytes.")

    pdf_bytes = bytes(pdf_bytes)

    if not pdf_bytes:
        raise ValueError("The PDF is empty.")

    if len(pdf_bytes) > MAX_PDF_SIZE:
        raise ValueError("Maximum PDF size is 200 MB.")

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    filename = clean_filename(filename)

    company_id = validate_company_id(company_id)

    file_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    file_size = len(pdf_bytes)

    # ------------------------------------------------------------------------
    # 1. Check for duplicate PDF
    # ------------------------------------------------------------------------

    existing = get_document_by_hash(file_hash)

    if existing:

        existing_path = get_managed_path(
            existing["file_path"]
        )

        if existing_path and existing_path.is_file():

            update_existing_document(
                document_id=existing["id"],
                company_id=company_id,
                document_type=document_type,
                reporting_period=reporting_period
            )

            return {
                "created": False,
                "duplicate": True,
                "document_id": existing["id"],
                "filename": existing["filename"],
                "company_id": company_id,
                "message": (
                    "This PDF is already indexed. "
                    "Document details were updated."
                )
            }

        # Original PDF is missing. Restore it.

        restored_path = save_original_pdf(
            filename,
            pdf_bytes,
            file_hash
        )

        try:

            update_existing_document(
                document_id=existing["id"],
                company_id=company_id,
                document_type=document_type,
                reporting_period=reporting_period,
                file_path=restored_path,
                file_size_bytes=file_size
            )

            return {
                "created": False,
                "duplicate": True,
                "document_id": existing["id"],
                "filename": existing["filename"],
                "company_id": company_id,
                "message": "Original PDF restored successfully."
            }

        except Exception:
            restored_path.unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------------
    # 2. Extract PDF pages
    # ------------------------------------------------------------------------

    pages = extract_pdf_pages(
        BytesIO(pdf_bytes)
    )

    if not pages:
        raise ValueError(
            "No readable text found. Scanned PDFs require OCR."
        )

    # ------------------------------------------------------------------------
    # 3. Create chunks
    # ------------------------------------------------------------------------

    chunks = split_pdf_pages(pages)

    if not chunks:
        raise ValueError(
            "No text chunks could be generated."
        )

    # ------------------------------------------------------------------------
    # 4. Save original PDF
    # ------------------------------------------------------------------------

    stored_path = save_original_pdf(
        filename,
        pdf_bytes,
        file_hash
    )

    try:

        # --------------------------------------------------------------------
        # 5. Upgrade an existing legacy document if it matches
        # --------------------------------------------------------------------

        adopted_id = upgrade_legacy_document(
            filename=filename,
            chunks=chunks,
            file_hash=file_hash,
            file_size=file_size,
            stored_path=stored_path,
            document_type=document_type,
            reporting_period=reporting_period,
            company_id=company_id
        )

        if adopted_id is not None:

            return {
                "created": False,
                "duplicate": False,
                "adopted": True,
                "document_id": adopted_id,
                "filename": filename,
                "company_id": company_id,
                "pages": len(pages),
                "chunks": len(chunks),
                "message": "Existing document upgraded successfully."
            }

        # --------------------------------------------------------------------
        # 6. Generate embeddings
        # --------------------------------------------------------------------

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        embeddings = generate_embeddings(texts)

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding count does not match chunk count."
            )

        for index, embedding in enumerate(embeddings):

            if len(embedding) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Embedding {index} must contain "
                    f"{EMBEDDING_DIMENSION} dimensions."
                )

        # --------------------------------------------------------------------
        # 7. Save document and chunks in PostgreSQL
        # --------------------------------------------------------------------

        document_id = save_document(
            filename=filename,
            chunks=chunks,
            embeddings=embeddings,
            file_path=str(stored_path),
            file_hash=file_hash,
            file_size_bytes=file_size,
            document_type=document_type,
            reporting_period=reporting_period,
            company_id=company_id,
            document_metadata={
                "total_chunks": len(chunks),
                "total_pages": len(pages),
                "sha256": file_hash,
                "storage_backend": "local"
            }
        )

        return {
            "created": True,
            "duplicate": False,
            "document_id": document_id,
            "filename": filename,
            "company_id": company_id,
            "pages": len(pages),
            "chunks": len(chunks),
            "message": "PDF uploaded and indexed successfully."
        }

    except IntegrityError:

        # A concurrent upload may have saved the same PDF.

        duplicate = get_document_by_hash(file_hash)

        if duplicate:

            stored_path.unlink(missing_ok=True)

            update_existing_document(
                document_id=duplicate["id"],
                company_id=company_id,
                document_type=document_type,
                reporting_period=reporting_period
            )

            return {
                "created": False,
                "duplicate": True,
                "document_id": duplicate["id"],
                "filename": duplicate["filename"],
                "company_id": company_id,
                "message": "This PDF is already indexed."
            }

        stored_path.unlink(missing_ok=True)
        raise

    except Exception:

        stored_path.unlink(missing_ok=True)
        raise


# ============================================================================
# DOCUMENT LIBRARY
# ============================================================================

def list_documents():
    """
    Return document details, company information,
    upload date, file size and chunk count.
    """

    with get_db_session() as session:

        rows = session.execute(
            select(
                FinancialDocument,
                func.count(DocumentChunk.id).label("chunk_count"),
                Company.name.label("company_name"),
                Company.ticker.label("company_ticker")
            )
            .outerjoin(
                DocumentChunk,
                DocumentChunk.document_id == FinancialDocument.id
            )
            .outerjoin(
                Company,
                FinancialDocument.company_id == Company.id
            )
            .group_by(
                FinancialDocument.id,
                Company.name,
                Company.ticker
            )
            .order_by(
                FinancialDocument.created_at.desc()
            )
        ).all()

        documents = []

        for row in rows:

            document = row[0]
            chunk_count = row.chunk_count

            metadata = dict(
                document.document_metadata or {}
            )

            stored_path = get_managed_path(
                document.file_path
            )

            file_exists = (
                stored_path is not None
                and stored_path.is_file()
            )

            documents.append({
                "id": document.id,
                "filename": document.filename,
                "document_type": document.document_type,
                "reporting_period": document.reporting_period,
                "created_at": document.created_at,
                "file_size_bytes": document.file_size_bytes,
                "file_exists": file_exists,
                "storage_status": (
                    "Stored"
                    if file_exists
                    else "Original PDF missing"
                ),
                "pages": metadata.get("total_pages"),
                "chunks": chunk_count,
                "file_hash": document.file_hash,
                "company_id": document.company_id,
                "company_name": row.company_name,
                "company_ticker": row.company_ticker
            })

        return documents


# ============================================================================
# DELETE DOCUMENT
# ============================================================================

def delete_document(document_id):
    """
    Delete a document and its associated chunks.

    The database transaction commits before removing the original file.
    """

    stored_path = None
    filename = None

    with get_db_session() as session:

        document = session.get(
            FinancialDocument,
            int(document_id)
        )

        if document is None:

            return {
                "deleted": False,
                "message": "Document not found."
            }

        filename = document.filename

        stored_path = get_managed_path(
            document.file_path
        )

        # SQLAlchemy relationship cascade deletes DocumentChunk records.

        session.delete(document)
        session.flush()

    # Delete the PDF only after the database transaction commits.

    file_removed = False
    file_error = None

    if stored_path and stored_path.is_file():

        try:
            stored_path.unlink(missing_ok=True)
            file_removed = True

        except OSError as error:
            file_error = str(error)

    return {
        "deleted": True,
        "filename": filename,
        "file_removed": file_removed,
        "file_error": file_error,
        "message": "Document record and chunks deleted."
    }

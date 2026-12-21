
from io import BytesIO
from pypdf import PdfReader


def extract_pdf_pages(pdf_file):
    """
    Extract text from each page of an uploaded PDF.

    Accepts a Streamlit UploadedFile or PDF bytes.
    Returns a list of dictionaries containing page text and metadata.
    """

    if hasattr(pdf_file, "getvalue"):
        pdf_bytes = pdf_file.getvalue()
    elif isinstance(pdf_file, bytes):
        pdf_bytes = pdf_file
    else:
        pdf_bytes = pdf_file.read()

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    reader = PdfReader(BytesIO(pdf_bytes))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported yet.")

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page_number": page_number,
                "content": text.strip()
            })

    if not pages:
        raise ValueError(
            "No readable text found. This may be a scanned PDF requiring OCR."
        )

    return pages

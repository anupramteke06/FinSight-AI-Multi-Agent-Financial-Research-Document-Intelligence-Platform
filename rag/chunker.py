
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_pdf_pages(pages, chunk_size=1000, chunk_overlap=150):
    """
    Split extracted PDF pages into smaller text chunks.
    Preserve the original page number in each chunk.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    chunk_index = 0

    for page in pages:
        page_number = page["page_number"]

        page_chunks = splitter.split_text(page["content"])

        for chunk_text in page_chunks:
            chunks.append({
                "chunk_index": chunk_index,
                "content": chunk_text,
                "metadata": {
                    "page_number": page_number
                }
            })

            chunk_index += 1

    return chunks

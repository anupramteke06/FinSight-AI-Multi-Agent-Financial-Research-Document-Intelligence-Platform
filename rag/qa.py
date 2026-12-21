
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from rag.retriever import retrieve_relevant_chunks


MODEL_NAME = "qwen/qwen3.8-27b"


def answer_document_question(
    question,
    document_id=None,
    company_id=None,
    top_k=5,
):
    """
    Answer questions using retrieved PDF content.

    Use document_id for one PDF, company_id for all PDFs
    associated with a company, or neither for global retrieval.
    """

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if document_id is None and company_id is None:
        raise ValueError(
            "Provide either document_id or company_id."
        )

    results = retrieve_relevant_chunks(
        question=question.strip(),
        top_k=top_k,
        document_id=document_id,
        company_id=company_id,
    )

    if not results:
        return {
            "answer": (
                "No relevant information was found in the selected "
                "document or company's uploaded documents."
            ),
            "sources": [],
        }

    context_parts = []

    for result in results:
        context_parts.append(
            f"Source file: {result['filename']}\n"
            f"Page: {result['page_number'] or 'Unknown'}\n"
            f"Content:\n{result['content']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        max_tokens=700,
    )

    messages = [
        SystemMessage(
            content=(
                "You are a financial document research assistant. "
                "Answer using only the supplied document context. "
                "Do not invent facts, dates, or financial figures. "
                "If the answer is not present in the context, clearly "
                "say that the documents do not provide the information. "
                "Cite the source filename and page number for factual "
                "claims whenever available. Distinguish facts from "
                "your interpretation."
            )
        ),
        HumanMessage(
            content=(
                f"Question:\n{question.strip()}\n\n"
                f"Document context:\n{context}"
            )
        ),
    ]

    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "sources": results,
    }

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    Chunk ONLY prose (docx, pdf).
    JSON/SQL docs are already embed-sized — do NOT split them.
    """
    prose = [d for d in docs if d.metadata.get("source_type") in ("docx", "pdf")]
    structured = [d for d in docs if d.metadata.get("source_type") in ("json", "sql")]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(prose) + structured

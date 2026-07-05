from typing import Optional
import httpx
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from src.config import GROQ_MODEL, TOP_K
from src.vectorstore import load_vectorstore

CONTEXTUALIZE_Q_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and the latest user question, rephrase the "
            "question as a standalone question that can be understood without the "
            "chat history. Do NOT answer it, just reformulate it if needed, "
            "otherwise return it as-is.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only the context below. "
            "If the answer isn't in the context, say you don't know.\n\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


def build_qa_chain(vectorstore: Optional[Chroma] = None):
    vectorstore = vectorstore or load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        max_retries=3,
        http_client=httpx.Client(limits=httpx.Limits(max_keepalive_connections=0)),
    )

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, CONTEXTUALIZE_Q_PROMPT
    )
    question_answer_chain = create_stuff_documents_chain(llm, QA_PROMPT)
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)

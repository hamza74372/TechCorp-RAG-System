# src/utils.py
from typing import List
# pyrefly: ignore [missing-module-attribute]
from langchain_core.messages import HumanMessage, AIMessage

def pretty_print_result(question: str, result: dict):
    print(f"\n{'=' * 70}\nQ: {question}\n{'-' * 70}")
    print(f"A: {result['answer']}\n")
    print("Retrieved chunks:")
    for i, doc in enumerate(result["context"], 1):
        src = doc.metadata.get("source", "?")
        rt = doc.metadata.get("record_type", "?")
        print(f"    [{i}] ({src} | {rt}) {doc.page_content[:100].replace(chr(10),' ')}...")

def conversation_step(chain, history: List, question: str) -> str:
    result = chain.invoke({"chat_history": history, "input": question})
    history.extend([
        HumanMessage(content=question),
        AIMessage(content=result["answer"]),
    ])
    return result["answer"]
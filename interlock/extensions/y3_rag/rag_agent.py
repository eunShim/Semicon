"""RAG agent — combines retriever + LLM to answer interlock questions.

Usage:
    rag = RAGAgent(DocumentStore + TFIDFRetriever + LLMInterface)
    answer = rag.ask("CVD-07에서 진공 인터락이 떴는데 어떻게 대응?")
    answer = rag.explain_event(diagnosis)  # automatic context from diagnosis
"""

from __future__ import annotations

from .retriever import TFIDFRetriever
from .mock_llm import LLMInterface


class RAGAgent:
    def __init__(self, retriever: TFIDFRetriever, llm: LLMInterface, k: int = 3):
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def ask(self, question: str, k: int = None) -> dict:
        docs = self.retriever.retrieve(question, k=k or self.k)
        answer = self.llm.generate(question, context_docs=docs)
        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": d.doc_id, "title": d.title, "score": s} for s, d in docs],
        }

    def explain_event(self, diagnosis, event) -> dict:
        """Build a natural-language question from a diagnosis and ask."""
        question = (
            f"{event.equipment_id}에서 {event.interlock_code} 인터락이 발생했고, "
            f"AI 모델은 {diagnosis.verdict.value}로 판단했습니다 "
            f"(신뢰도 {diagnosis.explanation.confidence:.1%}). "
            f"대응 절차와 관련 SOP를 알려주세요."
        )
        return self.ask(question)

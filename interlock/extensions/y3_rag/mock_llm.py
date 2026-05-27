"""LLM interface + template-based mock implementation.

Production: subclass LLMInterface to wrap OpenAI/Anthropic/Claude API or a
self-hosted fine-tuned model. The RAGAgent never touches the API directly.

The MockLLM here uses simple templates so the demo runs offline + free.
"""

from __future__ import annotations
from abc import ABC, abstractmethod


class LLMInterface(ABC):
    @abstractmethod
    def generate(self, prompt: str, context_docs: list = None, max_tokens: int = 512) -> str:
        """Generate a response. context_docs are pre-retrieved Documents."""


class MockLLM(LLMInterface):
    """Template-based responder — composes verdict + retrieved doc snippets.

    Stand-in for a real fine-tuned LLM. Output matches the format of an
    instruction-tuned response so the dashboard UX looks the same.
    """

    def generate(self, prompt: str, context_docs: list = None, max_tokens: int = 512) -> str:
        context_docs = context_docs or []
        if not context_docs:
            return f"[질문] {prompt}\n\n관련 문서를 찾지 못했습니다. 시니어 엔지니어 호출을 권장합니다."

        lines = [f"[질문] {prompt}", "", "관련 사내 문서:"]
        for score, doc in context_docs:
            lines.append(f"  · [{doc.doc_id}] {doc.title} (관련도 {score:.2f})")
        lines.append("")

        # Best document's first paragraph as the "answer"
        best = context_docs[0][1]
        first_para = best.body.split("\n\n")[0].strip()
        lines.append("[답변 요약]")
        lines.append(first_para)
        lines.append("")
        lines.append(f"※ 자세한 절차는 `{best.doc_id}` (§{best.metadata.get('section', '본문')}) 참조.")
        return "\n".join(lines)

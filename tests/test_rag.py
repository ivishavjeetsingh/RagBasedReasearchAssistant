import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

import rag


class FakeCollection:
    def __init__(self) -> None:
        self.queries: list[dict[str, object]] = []

    def count(self) -> int:
        return 1

    def query(self, **kwargs: object) -> dict[str, list[list[object]]]:
        self.queries.append(kwargs)
        return {
            "documents": [["The study evaluates network intrusion detection."]],
            "metadatas": [[{"source": "paper_001.pdf", "page": 3}]],
        }


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.prompts: list[object] = []

    def invoke(self, messages: object) -> AIMessage:
        self.prompts.append(messages)
        return AIMessage(content=self.responses.pop(0))


class RAGGraphTests(unittest.TestCase):
    def run_graph(
        self,
        responses: list[str],
        history: list[rag.ChatTurn] | None = None,
    ) -> tuple[dict[str, object], FakeLLM, FakeCollection]:
        llm = FakeLLM(responses)
        collection = FakeCollection()
        with (
            patch.object(rag, "ChatGoogleGenerativeAI", return_value=llm),
            patch.object(rag, "_create_vector_collection", return_value=collection),
        ):
            graph = rag.build_rag_graph("test-api-key")
            result = graph.invoke(
                {
                    "question": "What did the study evaluate?",
                    "history": history or [],
                    "search_query": "",
                    "context": "",
                    "sources": [],
                    "answer": "",
                }
            )
        return result, llm, collection

    def test_retrieves_passages_and_returns_cited_sources(self) -> None:
        result, llm, collection = self.run_graph(["The study evaluates intrusion detection [1]."])

        self.assertEqual(
            collection.queries[0]["query_texts"],
            ["What did the study evaluate?"],
        )
        self.assertEqual(result["answer"], "The study evaluates intrusion detection [1].")
        self.assertEqual(
            result["sources"],
            [
                {
                    "citation": "1",
                    "source": "paper_001.pdf",
                    "page": "3",
                    "text": "The study evaluates network intrusion detection.",
                }
            ],
        )
        self.assertEqual(len(llm.prompts), 1)

    def test_rewrites_follow_up_question_before_retrieval(self) -> None:
        history: list[rag.ChatTurn] = [
            {"role": "user", "content": "Tell me about the intrusion study."},
            {"role": "assistant", "content": "It evaluates network intrusion detection [1]."},
        ]
        _, llm, collection = self.run_graph(
            ["What dataset did the intrusion detection study evaluate?", "It evaluated a dataset [1]."],
            history,
        )

        self.assertEqual(
            collection.queries[0]["query_texts"],
            ["What dataset did the intrusion detection study evaluate?"],
        )
        self.assertEqual(len(llm.prompts), 2)


if __name__ == "__main__":
    unittest.main()

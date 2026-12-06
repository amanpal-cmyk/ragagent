"""Unit tests for document chunking, memory, prompt building, and helpers."""

import unittest

from langchain_core.documents import Document

from core.document_processor import chunk_documents, load_pdf
from core.llm_chain import build_prompt, format_chat_history, format_context
from core.memory import ConversationMemory
from utils.helpers import extract_unique_sources


class TestDocumentProcessor(unittest.TestCase):
    def test_load_missing_pdf_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_pdf("nonexistent_sample.pdf")

    def test_chunk_documents_empty_returns_empty(self) -> None:
        self.assertEqual(chunk_documents([]), [])

    def test_chunk_documents_splits_long_text(self) -> None:
        long_text = " ".join(["Retrieval augmented generation."] * 60)
        docs = [Document(page_content=long_text, metadata={"source": "notes.pdf", "page": 0})]
        chunks = chunk_documents(docs)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["source"], "notes.pdf")


class TestConversationMemory(unittest.TestCase):
    def test_memory_keeps_only_max_turns(self) -> None:
        memory = ConversationMemory(max_turns=3)
        for i in range(5):
            memory.add_turn(f"q{i}", f"a{i}")

        self.assertEqual(len(memory), 3)
        self.assertEqual(memory.get_history()[0], ("q2", "a2"))
        self.assertEqual(memory.get_history()[-1], ("q4", "a4"))

    def test_memory_clear(self) -> None:
        memory = ConversationMemory()
        memory.add_turn("hi", "hello")
        memory.clear()
        self.assertEqual(len(memory), 0)


class TestPromptAndSources(unittest.TestCase):
    def test_format_context_and_prompt(self) -> None:
        docs = [
            Document(
                page_content="FAISS performs fast similarity search.",
                metadata={"source": "/tmp/guide.pdf", "page": 1},
            )
        ]
        context = format_context(docs)
        self.assertIn("[Source 1: guide.pdf, Page 2]", context)

        history = format_chat_history([("What is FAISS?", "A vector index.")])
        self.assertIn("Human: What is FAISS?", history)
        self.assertIn("Assistant: A vector index.", history)

        prompt = build_prompt("How does FAISS work?", docs, [])
        self.assertIn("DocuMind", prompt)
        self.assertIn("How does FAISS work?", prompt)

    def test_extract_unique_sources_deduplicates_pages(self) -> None:
        docs = [
            Document(page_content="First chunk", metadata={"source": "a/doc.pdf", "page": 0}),
            Document(page_content="Second chunk same page", metadata={"source": "a/doc.pdf", "page": 0}),
            Document(page_content="Third chunk next page", metadata={"source": "a/doc.pdf", "page": 2}),
        ]
        sources = extract_unique_sources(docs)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["file"], "doc.pdf")
        self.assertEqual(sources[0]["page"], 1)
        self.assertEqual(sources[1]["page"], 3)


if __name__ == "__main__":
    unittest.main()

"""Formatting and source extraction helpers."""

import os
from typing import Dict, List

from langchain_core.documents import Document


def extract_unique_sources(docs: List[Document], snippet_length: int = 250) -> List[Dict]:
    """Deduplicate retrieved chunks by (filename, page) for citation display."""
    sources: List[Dict] = []
    seen = set()

    for doc in docs:
        fname = os.path.basename(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", 0) + 1
        key = (fname, page)
        if key in seen:
            continue

        seen.add(key)
        content = doc.page_content.strip()
        snippet = (
            content[:snippet_length] + "..."
            if len(content) > snippet_length
            else content
        )
        sources.append({"file": fname, "page": page, "snippet": snippet})

    return sources

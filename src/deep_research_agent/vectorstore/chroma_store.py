from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import chromadb
from chromadb.utils import embedding_functions

from deep_research_agent.models.document import PaperChunk


class ChromaStore:
    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "papers",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )

    def upsert_chunks(self, chunks: Iterable[PaperChunk]) -> None:
        ids: List[str] = []
        texts: List[str] = []
        metadatas: List[dict] = []
        for ch in chunks:
            ids.append(ch.chunk_id)
            texts.append(ch.text)
            meta = {
                "paper_id": ch.paper_id,
                "section": ch.section,
                "title": ch.metadata.title,
                "authors": ", ".join(ch.metadata.authors),
                "year": ch.metadata.year,
                "venue": ch.metadata.venue,
            }
            metadatas.append(meta)

        if ids:
            self.collection.upsert(ids=ids, documents=texts, metadatas=metadatas)

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        where: Optional[dict] = None,
    ) -> List[dict]:
        kwargs = {"query_texts": [query], "n_results": k}
        if where:
            kwargs["where"] = where
        res = self.collection.query(**kwargs)
        results: List[dict] = []
        for i in range(len(res.get("ids", [])[0])):
            results.append(
                {
                    "id": res["ids"][0][i],
                    "document": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i],
                    "distance": res["distances"][0][i] if "distances" in res else None,
                }
            )
        return results


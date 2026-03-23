import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import pickle

class RAGEngine:
    def __init__(self, json_path, index_path="rag/faiss_index.bin"):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.documents = [
            d.get("text", "") for d in data if d.get("text")
        ]

        self.index_path = index_path

        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        else:
            self._build_index()

    def _build_index(self):
        embeddings = self.model.encode(
            self.documents,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

        faiss.write_index(self.index, self.index_path)

    def query(self, text, k=3):
        query_embedding = self.model.encode([text], convert_to_numpy=True)

        distances, indices = self.index.search(query_embedding, k)

        results = []
        for i in indices[0]:
            results.append(self.documents[i])

        return results
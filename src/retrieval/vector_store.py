import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from .embedder import SentenceTransformerEmbedder


CHROMA_DIR = Path(__file__).resolve().parents[2] / "chroma_db"
CHUNKS_FILE = Path(__file__).resolve().parents[2] / "data" / "chunks" / "all_chunks.json"


class ChromaVectorStore:
	def __init__(self, collection_name: str = "scientific_papers") -> None:
		CHROMA_DIR.mkdir(parents=True, exist_ok=True)
		self.client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
		self.collection = self.client.get_or_create_collection(name=collection_name)

	def build_index(self, chunks: List[Dict[str, Any]], embedder: SentenceTransformerEmbedder) -> None:
		texts = [c["text_content"] for c in chunks]
		embs = embedder.embed_documents(texts)
		ids = [f"{i}" for i in range(len(chunks))]
		metadatas = [c.get("metadata", {}) for c in chunks]
		
		# Process in smaller batches to avoid ChromaDB limit
		batch_size = 5000
		for i in range(0, len(chunks), batch_size):
			end_idx = min(i + batch_size, len(chunks))
			batch_ids = ids[i:end_idx]
			batch_embs = embs[i:end_idx]
			batch_texts = texts[i:end_idx]
			batch_metadatas = metadatas[i:end_idx]
			
			print(f"Inserting batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size} ({len(batch_ids)} items)")
			self.collection.upsert(ids=batch_ids, embeddings=batch_embs, documents=batch_texts, metadatas=batch_metadatas)

	def query(self, query_text: str, embedder: SentenceTransformerEmbedder, n_results: int = 5) -> List[Dict[str, Any]]:
		q = embedder.embed_query(query_text)
		res = self.collection.query(query_embeddings=[q], n_results=n_results)
		out: List[Dict[str, Any]] = []
		for i in range(len(res.get("ids", [[]])[0])):
			out.append({
				"id": res["ids"][0][i],
				"text_content": res["documents"][0][i],
				"metadata": res["metadatas"][0][i],
				"distance": res.get("distances", [[None]])[0][i],
			})
		return out


def _load_all_chunks() -> List[Dict[str, Any]]:
	with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
		return json.load(f)


def main() -> None:
	embedder = SentenceTransformerEmbedder()
	store = ChromaVectorStore()
	chunks = _load_all_chunks()
	store.build_index(chunks, embedder)
	print("Chroma index built.")


if __name__ == "__main__":
	main()



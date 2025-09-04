from typing import List

from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedder:
	def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
		self.model = SentenceTransformer(model_name)

	def embed_documents(self, texts: List[str]) -> List[List[float]]:
		embeddings = self.model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=False)
		return [e.tolist() for e in embeddings]

	def embed_query(self, text: str) -> List[float]:
		return self.embed_documents([text])[0]



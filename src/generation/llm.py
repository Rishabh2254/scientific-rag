from typing import List, Dict, Any

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


DEFAULT_MODEL = "gpt2"


class RAGGenerator:
	def __init__(self, model_name: str = DEFAULT_MODEL, device: str = None) -> None:
		self.tokenizer = AutoTokenizer.from_pretrained(model_name)
		self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
		self.pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)

	def _build_context(self, context_chunks: List[Dict[str, Any]]) -> str:
		parts = []
		for i, ch in enumerate(context_chunks):
			meta = ch.get("metadata", {})
			src = meta.get("source_paper_id", "unknown")
			section = meta.get("section_header", "")
			ctype = meta.get("content_type", "")
			parts.append(f"[Source: {src} | Section: {section} | Type: {ctype}]\n{ch.get('text_content','')}")
		return "\n\n".join(parts)

	def _build_prompt(self, query: str, context: str) -> str:
		instructions = (
			"You are a scientific expert. Answer the user's question strictly and only using the provided context. "
			"Cite sources for every claim using [Source: <source_paper_id>] notation. "
			"Preserve LaTeX as-is for equations. If unsure, say you don't know.\n\n"
		)
		prompt = f"{instructions}Context:\n{context}\n\nQuestion: {query}\nAnswer:"
		return prompt

	def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
		context = self._build_context(context_chunks)
		prompt = self._build_prompt(query, context)
		
		# Generate with better parameters for DialoGPT
		out = self.pipe(
			prompt, 
			max_new_tokens=200, 
			do_sample=True, 
			temperature=0.7,
			top_p=0.9,
			pad_token_id=self.tokenizer.eos_token_id
		)
		
		generated_text = out[0]["generated_text"][len(prompt):].strip()
		
		# If no meaningful answer, provide a fallback
		if not generated_text or len(generated_text) < 10:
			return f"Based on the retrieved sources, here are the relevant findings related to '{query}':\n\n{context[:500]}..."
		
		return generated_text



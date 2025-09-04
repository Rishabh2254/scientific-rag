import json
from pathlib import Path
from typing import Any, Dict, List


PARSED_DIR = Path(__file__).resolve().parents[2] / "data" / "parsed_json"
CHUNKS_DIR = Path(__file__).resolve().parents[2] / "data" / "chunks"


def _yield_chunks_from_paper(paper: Dict[str, Any]) -> List[Dict[str, Any]]:
	chunks: List[Dict[str, Any]] = []
	paper_id = paper.get("source_paper_id")
	# Abstract as a single chunk
	abstract = paper.get("abstract")
	if abstract:
		chunks.append({
			"text_content": abstract,
			"metadata": {
				"source_paper_id": paper_id,
				"section_header": "Abstract",
				"content_type": "abstract",
			},
		})
	for section in paper.get("sections", []):
		header = section.get("header") or "Section"
		for el in section.get("elements", []):
			etype = el.get("type")
			text = el.get("text")
			if not text and etype != "Table":
				continue
			if etype in ("NarrativeText", "ListItem"):
				chunks.append({
					"text_content": text,
					"metadata": {
						"source_paper_id": paper_id,
						"section_header": header,
						"content_type": "paragraph",
					},
				})
			elif etype == "Table":
				caption = None
				try:
					caption = el.get("metadata", {}).get("text_as_html") or el.get("text")
				except Exception:
					caption = el.get("text")
				chunks.append({
					"text_content": f"Table: {caption}",
					"metadata": {
						"source_paper_id": paper_id,
						"section_header": header,
						"content_type": "table",
					},
				})
			elif etype == "ImagePotentialEquation":
				chunks.append({
					"text_content": "[ImagePotentialEquation]",
					"metadata": {
						"source_paper_id": paper_id,
						"section_header": header,
						"content_type": "equation_image_placeholder",
					},
				})
	return chunks


def chunk_parsed_paper(json_data: Dict[str, Any]) -> List[Dict[str, Any]]:
	return _yield_chunks_from_paper(json_data)


def chunk_all() -> None:
	CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
	all_chunks: List[Dict[str, Any]] = []
	successful_files = 0
	failed_files = 0
	
	for jf in PARSED_DIR.glob("*.json"):
		try:
			with open(jf, "r", encoding="utf-8") as f:
				paper = json.load(f)
			chunks = chunk_parsed_paper(paper)
			all_chunks.extend(chunks)
			successful_files += 1
		except (json.JSONDecodeError, Exception) as e:
			print(f"Failed to process {jf.name}: {e}")
			failed_files += 1
			continue
	
	out = CHUNKS_DIR / "all_chunks.json"
	with open(out, "w", encoding="utf-8") as f:
		json.dump(all_chunks, f, ensure_ascii=False, indent=2)
	print(f"Processed {successful_files} files successfully, {failed_files} failed")
	print(f"Wrote {len(all_chunks)} chunks → {out}")


if __name__ == "__main__":
	chunk_all()



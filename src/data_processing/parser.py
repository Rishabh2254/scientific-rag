import json
from pathlib import Path
from typing import Any, Dict, List

from unstructured.partition.pdf import partition_pdf


RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw_pdfs"
PARSED_DIR = Path(__file__).resolve().parents[2] / "data" / "parsed_json"


def parse_scientific_pdf(pdf_path: str) -> Dict[str, Any]:
	"""Parse a scientific PDF into a structured JSON-like dict.

	Uses Unstructured hi_res strategy to partition elements, capturing titles,
	narrative text, lists, tables, and images (potential equations placeholder).
	"""
	els = partition_pdf(filename=pdf_path, strategy="hi_res")
	# Basic paper container; metadata may be enriched with actual title/author extraction later
	paper: Dict[str, Any] = {
		"source_paper_id": Path(pdf_path).stem,
		"title": None,
		"authors": [],
		"abstract": None,
		"sections": [],
	}

	current_section = {"header": "Introduction", "elements": []}

	for el in els:
		etype = el.category if hasattr(el, "category") else el.__class__.__name__
		text = getattr(el, "text", None)
		# Map categories
		if etype == "Title" and not paper["title"]:
			paper["title"] = text
		elif etype == "Abstract":
			paper["abstract"] = text
		elif etype in ("NarrativeText", "ListItem"):
			current_section["elements"].append({
				"type": etype,
				"text": text,
			})
		elif etype == "Table":
			# Convert metadata to JSON-serializable format
			metadata = getattr(el, "metadata", {})
			serializable_metadata = {}
			if hasattr(metadata, '__dict__'):
				serializable_metadata = {k: str(v) for k, v in metadata.__dict__.items()}
			elif isinstance(metadata, dict):
				serializable_metadata = {k: str(v) for k, v in metadata.items()}
			
			current_section["elements"].append({
				"type": "Table",
				"text": text,
				"metadata": serializable_metadata,
			})
		elif etype == "Image":
			# Placeholder for vision-to-LaTeX equation detection
			metadata = getattr(el, "metadata", {})
			serializable_metadata = {}
			if hasattr(metadata, '__dict__'):
				serializable_metadata = {k: str(v) for k, v in metadata.__dict__.items()}
			elif isinstance(metadata, dict):
				serializable_metadata = {k: str(v) for k, v in metadata.items()}
			
			current_section["elements"].append({
				"type": "ImagePotentialEquation",
				"text": None,
				"metadata": serializable_metadata,
			})
		elif etype == "Header":
			# Start a new section
			if current_section["elements"]:
				paper["sections"].append(current_section)
			current_section = {"header": text or "Section", "elements": []}
		else:
			# Fallback bucket for other types
			current_section["elements"].append({
				"type": etype,
				"text": text,
			})

	# Append last section if it has content
	if current_section["elements"]:
		paper["sections"].append(current_section)

	return paper


def parse_all_pdfs() -> None:
	PARSED_DIR.mkdir(parents=True, exist_ok=True)
	for pdf in RAW_DIR.glob("*.pdf"):
		out_path = PARSED_DIR / f"{pdf.stem}.json"
		if out_path.exists():
			continue
		try:
			paper = parse_scientific_pdf(str(pdf))
			with open(out_path, "w", encoding="utf-8") as f:
				json.dump(paper, f, ensure_ascii=False, indent=2)
		except Exception as e:
			print(f"Failed to parse {pdf.name}: {e}")


if __name__ == "__main__":
	parse_all_pdfs()



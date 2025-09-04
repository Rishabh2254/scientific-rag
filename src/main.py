from pathlib import Path

from src.data_processing.downloader import main as download_main
from src.data_processing.parser import parse_all_pdfs
from src.data_processing.chunker import chunk_all
from src.retrieval.vector_store import main as vector_main


def run_all() -> None:
	print("Downloading PDFs...")
	download_main()
	print("Parsing PDFs...")
	parse_all_pdfs()
	print("Chunking parsed JSON...")
	chunk_all()
	print("Building vector index...")
	vector_main()
	print("Pipeline complete.")


if __name__ == "__main__":
	run_all()



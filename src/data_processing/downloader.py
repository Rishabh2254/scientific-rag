import os
from pathlib import Path
from typing import List

import arxiv


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw_pdfs"
CATEGORY = "q-bio.NC"
MAX_RESULTS = 100


def ensure_dirs() -> None:
	DATA_DIR.mkdir(parents=True, exist_ok=True)


def fetch_latest_qbio_nc(max_results: int = MAX_RESULTS) -> List[arxiv.Result]:
	search = arxiv.Search(
		query=f"cat:{CATEGORY}",
		sort_by=arxiv.SortCriterion.SubmittedDate,
		sort_order=arxiv.SortOrder.Descending,
		max_results=max_results,
	)
	client = arxiv.Client()
	results = list(client.results(search))
	return results


def download_pdfs(results: List[arxiv.Result]) -> None:
	for result in results:
		paper_id = result.get_short_id()
		pdf_path = DATA_DIR / f"{paper_id}.pdf"
		if pdf_path.exists():
			continue
		try:
			result.download_pdf(filename=str(pdf_path))
		except Exception as e:
			print(f"Failed to download {paper_id}: {e}")


def main() -> None:
	ensure_dirs()
	results = fetch_latest_qbio_nc()
	print(f"Found {len(results)} results in {CATEGORY}")
	download_pdfs(results)
	print(f"Downloads complete: {DATA_DIR}")


if __name__ == "__main__":
	main()



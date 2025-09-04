# 🔬 Scientific Literature RAG System

This project is a domain-specific Retrieval-Augmented Generation (RAG) system designed to tackle the challenge of information retrieval from dense scientific literature. It ingests a collection of research papers from a specific domain (e.g., Physics from arXiv), indexes them in a vector database, and uses a Large Language Model (LLM) to answer natural language questions.

The system is engineered to understand technical terminology, parse mathematical notations, and provide accurate, synthesized answers complete with citations to the original source documents, effectively creating an intelligent research assistant. This system processes arXiv papers from the Quantitative Biology category and provides AI-powered answers with verifiable citations.

## 🚀 Live Demo

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/your-username/scientific-rag)

## ✨ Features

- 📚 **92 Research Papers** from arXiv q-bio.NC category
- 🔍 **19,041 Text Chunks** for comprehensive retrieval
- 🤖 **AI-Powered Answers** with open-source language models
- 📖 **Verifiable Citations** with source paper references
- 🎨 **Modern UI** with responsive design
- ⚡ **Fast Retrieval** using BGE embeddings and ChromaDB

## 🛠️ Technology Stack

- **Embeddings**: BAAI/bge-small-en-v1.5
- **Vector Database**: ChromaDB
- **Language Model**: GPT-2 / DialoGPT
- **Frontend**: Streamlit
- **PDF Processing**: Unstructured
- **Data Source**: arXiv API

### Quickstart
1) Python 3.10+ recommended. On Windows, use a virtual environment.

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2) External dependencies for Unstructured PDF parsing (Windows):
- Install Poppler (`pdftoppm`/`pdftocairo`) and Tesseract OCR, and ensure they are on PATH.

3) Download the latest papers (100 most recent `q-bio.NC`):
```bash
python -m src.data_processing.downloader
```

4) Parse PDFs and produce structured JSON:
```bash
python -m src.data_processing.parser
```

5) Chunk parsed papers into retrievable units:
```bash
python -m src.data_processing.chunker
```

6) Build embeddings and vector index (Chroma):
```bash
python -m src.retrieval.vector_store
```

7) Launch the Streamlit app:
```bash
streamlit run app/app.py
```

### Configuration
- Default categories and limits are defined in the respective scripts; adjust as needed.
- Chroma persistence directory: `./chroma_db`

### Notes on Models and Licenses
- For open-source compliance, we default to `Qwen/Qwen2.5-7B-Instruct` for generation. You may switch to another fully open-source model that fits your hardware (e.g., `mistralai/Mistral-7B-Instruct-v0.2`).
- Embeddings use `BAAI/bge-large-en-v1.5`.

### Project Structure
```
/scientific-rag
|-- /data
|   |-- /raw_pdfs
|   |-- /parsed_json
|   |-- /chunks
|-- /notebooks
|   |-- 01_data_acquisition.ipynb
|   |-- 02_parsing_and_chunking.ipynb
|   |-- 03_embedding_finetuning.ipynb
|-- /src
|   |-- /data_processing
|   |   |-- __init__.py
|   |   |-- downloader.py
|   |   |-- parser.py
|   |   |-- chunker.py
|   |-- /retrieval
|   |   |-- __init__.py
|   |   |-- vector_store.py
|   |   |-- embedder.py
|   |-- /generation
|   |   |-- __init__.py
|   |   |-- llm.py
|   |-- main.py
|-- /app
|   |-- app.py
|-- requirements.txt
|-- README.md
```

### End-to-End Orchestration
You can also run the end-to-end pipeline via:
```bash
python -m src.main
```

This will attempt to download, parse, chunk, embed, and index before the app stage.



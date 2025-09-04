import json
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval.embedder import SentenceTransformerEmbedder
from src.retrieval.vector_store import ChromaVectorStore
from src.generation.llm import RAGGenerator

# Page configuration
st.set_page_config(
    page_title="Scientific Literature RAG System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #1f77b4;
        --secondary-color: #ff7f0e;
        --accent-color: #2ca02c;
        --background-color: #f8f9fa;
        --text-color: #2c3e50;
        --card-background: #ffffff;
        --border-color: #e1e5e9;
    }

    /* Global styles */
    .main {
        padding-top: 2rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    .main-header h1 {
        font-size: 3rem;
        margin: 0;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
    }

    /* Search section */
    .search-container {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
        border: 1px solid var(--border-color);
    }
    
    .search-input {
        font-size: 1.1rem;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #e1e5e9;
        transition: all 0.3s ease;
    }
    
    .search-input:focus {
        border-color: var(--primary-color);
        box-shadow: 0 0 0 3px rgba(31, 119, 180, 0.1);
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-size: 1.1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }

    /* Answer section */
    .answer-container {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        margin-bottom: 2rem;
        border-left: 5px solid var(--accent-color);
    }
    
    .answer-header {
        color: var(--accent-color);
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
    }
    
    .answer-header::before {
        content: "💡";
        margin-right: 0.5rem;
        font-size: 1.8rem;
    }

    /* Sources section */
    .sources-container {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid var(--secondary-color);
    }
    
    .sources-header {
        color: var(--secondary-color);
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
    }
    
    .sources-header::before {
        content: "📚";
        margin-right: 0.5rem;
        font-size: 1.8rem;
    }
    
    .source-item {
        background: #f8f9fa;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 10px;
        border-left: 3px solid var(--primary-color);
        transition: all 0.3s ease;
    }
    
    .source-item:hover {
        background: #e9ecef;
        transform: translateX(5px);
    }
    
    .source-paper {
        font-weight: 700;
        color: var(--primary-color);
        font-size: 1.1rem;
    }
    
    .source-meta {
        color: #6c757d;
        font-size: 0.9rem;
        margin-top: 0.25rem;
    }

    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    .sidebar-header {
        background: var(--primary-color);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        text-align: center;
        font-weight: 700;
    }

    /* Stats section */
    .stats-container {
        display: flex;
        justify-content: space-around;
        margin: 2rem 0;
        gap: 1rem;
    }
    
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        flex: 1;
        border-top: 4px solid var(--primary-color);
    }
    
    .stat-number {
        font-size: 2rem;
        font-weight: 700;
        color: var(--primary-color);
        margin: 0;
    }
    
    .stat-label {
        color: #6c757d;
        font-size: 0.9rem;
        margin: 0.5rem 0 0 0;
    }

    /* Loading animation */
    .loading-spinner {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 2rem;
    }

    /* Responsive design */
    @media (max-width: 768px) {
        .main-header h1 {
            font-size: 2rem;
        }
        
        .stats-container {
            flex-direction: column;
        }
    }
</style>
""", unsafe_allow_html=True)

# Header section
st.markdown("""
<div class="main-header">
    <h1>🔬 Scientific Literature RAG System</h1>
    <p>Ask questions about Quantitative Biology research papers and get AI-powered answers with citations</p>
</div>
""", unsafe_allow_html=True)

# Stats section
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">92</div>
        <div class="stat-label">Research Papers</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">19,041</div>
        <div class="stat-label">Text Chunks</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">q-bio.NC</div>
        <div class="stat-label">arXiv Category</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">BGE-Small</div>
        <div class="stat-label">Embedding Model</div>
    </div>
    """, unsafe_allow_html=True)

# Sidebar configuration
with st.sidebar:
    st.markdown("""
    <div class="sidebar-header">
        ⚙️ Configuration
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 🔍 Retrieval Settings")
    n_results = st.slider("Number of sources to retrieve", 1, 10, 5, help="More sources = more comprehensive answers")
    
    st.markdown("### 🤖 Model Settings")
    model_name = st.selectbox(
        "Language Model",
        ["gpt2", "microsoft/DialoGPT-medium", "distilgpt2"],
        help="Choose the model for generating answers"
    )
    
    st.markdown("### 📊 System Info")
    st.info("""
    **Current Status:**
    - ✅ Vector index built
    - ✅ Embeddings ready
    - ✅ Ready for queries
    """)

# Main search interface


# Search input
query = st.text_input(
    "",
    placeholder="e.g., What are the latest findings in neural networks?",
    help="Ask any question about the research papers in our database"
)

# Search button
if st.button("🔍 Search & Generate Answer", type="primary"):
    if query:
        with st.spinner("🔍 Retrieving relevant sources and generating answer..."):
            try:
                # Initialize components
                embedder = SentenceTransformerEmbedder()
                store = ChromaVectorStore()
                
                # Retrieve relevant chunks
                results = store.query(query_text=query, embedder=embedder, n_results=n_results)
                
                # Generate answer
                generator = RAGGenerator(model_name=model_name)
                answer = generator.generate_answer(query, results)
                
                # Display answer
                st.markdown("""
                <div class="answer-container">
                    <div class="answer-header">AI-Generated Answer</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(answer)
                
                # Display sources
                st.markdown("""
                <div class="sources-container">
                    <div class="sources-header">📚 Source Papers</div>
                </div>
                """, unsafe_allow_html=True)
                
                for i, r in enumerate(results, 1):
                    source_paper = r['metadata'].get('source_paper_id', 'unknown')
                    section = r['metadata'].get('section_header', 'Unknown section')
                    content_type = r['metadata'].get('content_type', 'unknown')
                    
                    st.markdown(f"""
                    <div class="source-item">
                        <div class="source-paper">📄 Paper {i}: {source_paper}</div>
                        <div class="source-meta">
                            <strong>Section:</strong> {section} | 
                            <strong>Type:</strong> {content_type}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("💡 Try a different question or check if the vector index is properly built.")
    else:
        st.warning("⚠️ Please enter a question to search.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6c757d; padding: 2rem;">
    <p><strong>Scientific Literature RAG System</strong></p>
    <p>Powered by BGE embeddings, ChromaDB, and open-source language models</p>
    <p>Built with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)



"""
Scientific Literature RAG System - Main Application
Deployment entry point for Hugging Face Spaces
"""

import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import and run the main app
from app.app import *

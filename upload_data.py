"""
Script to upload pre-built data to Hugging Face Spaces
Run this locally to upload your processed data
"""

import os
import shutil
from pathlib import Path

def upload_data_to_spaces():
    """Upload the processed data to Hugging Face Spaces"""
    
    # Create data directory structure
    data_dirs = ["data/chunks", "chroma_db"]
    
    for dir_name in data_dirs:
        if Path(dir_name).exists():
            print(f"✅ Found {dir_name}")
        else:
            print(f"❌ Missing {dir_name}")
            print("Please run the full pipeline first to generate data")

if __name__ == "__main__":
    upload_data_to_spaces()

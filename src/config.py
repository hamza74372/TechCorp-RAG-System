import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma"

# file paths
POLICY_DOC = DATA_DIR / "company_policies.docx"
HANDDBOOK_PDF = DATA_DIR / "employee_handbook.pdf"
PRODUCTS_JSON = DATA_DIR / "products.json"
COMPANY_DB = DATA_DIR / "company.db"

# Chroma DB
COLLECTION_NAME = "techcorp_rag"

# embedding models
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM
GROQ_MODEL = "llama-3.1-8b-instant"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3

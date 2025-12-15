import os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# 1. Configuration
DATA_PATH = "data/manual.pdf"
DB_PATH = "data/vector_db"

# 2. Initialize Embedding Model (The "Librarian")
# We use all-MiniLM-L6-v2. It's tiny (80MB), fast, and standard for local RAG.
print("Loading embedding model...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Setup Vector Database (ChromaDB)
# We use persistent storage so we don't have to re-index every time.
client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(
    name="manual_pages",
    metadata={"hnsw:space": "cosine"} # Cosine similarity is best for text search
)

# 4. Read and Chunk the PDF
print(f"Processing {DATA_PATH}...")
reader = PdfReader(DATA_PATH)

documents = []
metadatas = []
ids = []

print("Extracting text from pages...")
for i, page in enumerate(reader.pages):
    text = page.extract_text()
    if text and len(text) > 50: # Skip empty/image-only pages
        # Store the text
        documents.append(text)
        # Store the page number (Visual confirmation for the user)
        metadatas.append({"page": i + 1, "source": "Voron 2.4 Manual"})
        ids.append(f"page_{i+1}")

# 5. Add to Database
# Chroma handles the embedding conversion automatically if we provide the text
print(f"Indexing {len(documents)} pages into Vector DB... (This uses CPU)")
collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)

print(f"SUCCESS: {len(documents)} pages indexed in {DB_PATH}")

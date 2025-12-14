from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

print("📥 Loading documents...")
docs = SimpleDirectoryReader(
    "./data",
    recursive=True,
    required_exts=[".pdf", ".md"],
).load_data()

print(f"📄 Loaded {len(docs)} documents")

# Embedding model (bge-m3)
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-m3",
    device="cpu",  # change to "cuda" if you have GPU
    embed_batch_size=4,  # keep small for CPU
)

Settings.embed_model = embed_model
Settings.llm = None  # disable LLM for ingestion

# Chroma persistent DB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("bcrec_docs")

vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

print("🧠 Creating embeddings...")
VectorStoreIndex.from_documents(
    docs,
    storage_context=storage_context,
    show_progress=True,
)

print("✅ Ingestion complete")
print("📦 Total chunks:", collection.count())

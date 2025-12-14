# app.py
import os
from dotenv import load_dotenv
import streamlit as st
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.google_genai import GoogleGenAI

# Load environment variable
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY")

# Streamlit setup
st.set_page_config(page_title="BCREC RAG Chatbot", page_icon="🎓")
st.title("Cortex")
st.caption("College-related answers, available in your native language.")


# Load chat engine
@st.cache_resource(show_spinner=True)
def load_chat_engine():
    # Embedding (must match ingest)
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-m3",
        device="cpu",
    )

    # LLM: Gooogle Gemini
    Settings.llm = GoogleGenAI(
        model="gemini-2.5-flash-lite",
        api_key=API_KEY,
        additional_kwargs={
            "temperature": 0.1,
            "num_predict": 200,  # keep responses short & fast
        },
        system_prompt=(
            "You are an academic assistant for Dr. B. C. Roy Engineering College (BCREC). "
            "Answer ONLY using the provided context. "
            "Do NOT use outside knowledge. "
            "If the answer is not explicitly present, reply exactly: 'I do not know.' "
            "If the question is not about BCREC, reply exactly: 'This question is outside my scope.' "
            "Reply in the same language and script as the question."
        ),
    )

    # Load Chroma
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_collection("bcrec_docs")

    vector_store = ChromaVectorStore(chroma_collection=collection)
    StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_vector_store(vector_store)

    # Chat engine with streaming
    return index.as_chat_engine(
        chat_mode="condense_question",
        streaming=True,
        similarity_top_k=3,  # important for speed
    )


chat_engine = load_chat_engine()


# Session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me about admissions, syllabus, notices, or departments at BCREC.",
        }
    ]


# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# Chat input
prompt = st.chat_input("Ask Cortex...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # Stream assistant response
    with st.chat_message("assistant"):
        response = chat_engine.stream_chat(prompt)
        st.write_stream(response.response_gen)

    # Save final response text
    st.session_state.messages.append(
        {"role": "assistant", "content": response.response}
    )

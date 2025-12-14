# 🧠 Cortex

**Context-Aware Retrieval Chat**

Cortex is a **multilingual Retrieval-Augmented Generation (RAG) chatbot** that answers college-related questions using **official documents**.
It supports **English, Hindi, Bengali, and romanized variants**, and responds **strictly based on retrieved context**.

---

## ✨ Features

- 🌍 Multilingual Q&A (EN / HI / BN / Romanized)
- 📄 Document-grounded answers (RAG)
- 🔎 ChromaDB vector search
- 🧠 Google Gemini for response generation
- 📐 bge-m3 embeddings (multilingual)
- 💬 Streaming UI with Streamlit
- 🚫 No hallucinations (context-only answers)

---

## 🛠️ Stack

- **LLM:** Google Gemini
- **Embeddings:** BAAI/bge-m3
- **Vector DB:** ChromaDB
- **Framework:** LlamaIndex
- **UI:** Streamlit

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
uv run ingest.py      # one-time embedding
streamlit run app.py
```

Add documents to `data/` before ingestion.

---

## 🌍 Language Behavior

Cortex replies in the **same language and script** as the user query:

- English
- Hindi
- Bengali
- Romanized Hindi / Bengali

---

## 🛡️ Reliability

- Uses **only retrieved documents**
- Returns _“I do not know”_ when information is missing
- Rejects unrelated questions

---

## 📌 Use Case

Built for **college / institutional knowledge bases**, but adaptable to:

- Universities
- Internal documentation
- Policy & handbook Q&A

---

## 📜 License

[MIT](LICENSE)

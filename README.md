# 🧠 InsightBot: News Research Tool  
*(Add project screenshot or demo GIF here)*  

**InsightBot** is an **AI-powered news research assistant** that extracts, summarizes, and answers questions from live or static news articles.  
It leverages a **Retrieval-Augmented Generation (RAG)** pipeline built with **LangChain**, **FAISS**, **HuggingFace embeddings**, and **Google Gemini 2.5 Flash**, all through an intuitive **Streamlit** interface.

---

## 🚀 Key Features
- 🌐 Fetches and processes **multiple live news URLs**
- 🧩 Splits large articles into **context-aware chunks**
- 🧠 Generates **semantic embeddings** using HuggingFace MiniLM
- ⚡ Stores and retrieves vectors via **FAISS** for fast search
- 🤖 Uses **Gemini 2.5 Flash** for summarization & Q&A
- 💾 Caches embeddings locally for reuse
- 🖥️ Interactive and minimalist **Streamlit UI**

---

## 🧠 Tech Stack Overview

| **Layer** | **Technology** |
|------------|----------------|
| 🖥️ **Frontend / UI** | Streamlit |
| 🌐 **Document Loader** | LangChain `WebBaseLoader` |
| ✂️ **Text Processing** | `RecursiveCharacterTextSplitter` |
| 🧩 **Vector Store** | FAISS (Facebook AI Similarity Search) |
| 🔡 **Embeddings** | HuggingFace `MiniLM-L6-v2` |
| 🤖 **LLM** | Google Gemini 2.5 Flash |
| 💾 **Persistence** | Local FAISS pickle index |


---
## 💡 How It Works

1. **🔗 Input URLs**  
   → Users provide up to **three live article links** through the Streamlit sidebar.  

2. **📰 Data Extraction**  
   → `WebBaseLoader` scrapes and cleans the **HTML content** from each URL.  

3. **🧱 Chunking**  
   → The text is split into **context-aware segments (≈1000 characters each)** using `RecursiveCharacterTextSplitter`.  

4. **🧠 Embedding Generation**  
   → Each chunk is converted into **semantic embeddings** using HuggingFace `MiniLM-L6-v2`.  

5. **⚙️ Vector Storage**  
   → These embeddings are indexed in **FAISS** for high-speed similarity search and retrieval.  

6. **❓ Query Processing**  
   → When a user asks a question, the system retrieves the **most relevant document chunks**.  

7. **🗣️ Response Generation**  
   → **Gemini 2.5 Flash** synthesizes a **contextual, summarized answer** grounded in retrieved sources.  

8. **📊 Output Display**  
   → Results and sources are rendered neatly on the **Streamlit dashboard**.

---
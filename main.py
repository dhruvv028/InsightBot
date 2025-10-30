import os
import pickle
import time
import streamlit as st
from dotenv import load_dotenv

# LangChain Core
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import WebBaseLoader

# Google Gemini (Generative AI)
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

st.title("🧠 InsightBot: News Research Tool")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url.strip())

process_url_clicked = st.sidebar.button("Process URLs")
file_path = "faiss_store_geminiai.pkl"

main_placeholder = st.empty()

# ✅ Initialize Gemini 2.5 Flash model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
    max_output_tokens=512
)

if process_url_clicked:
    st.info("⏳ Loading data from provided URLs...")

    # ✅ Use WebBaseLoader for proper HTML text extraction
    loader = WebBaseLoader([u for u in urls if u])
    data = loader.load()

    if not data:
        st.error("❌ No data could be loaded from these URLs. Try different or static news sites.")
    else:
        # ✅ Show data preview
        for i, doc in enumerate(data):
            st.write(f"✅ Loaded document {i+1} | {len(doc.page_content)} characters")

        # ✅ Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            separators=['\n\n', '\n', '.', ','],
            chunk_size=1000
        )
        docs = text_splitter.split_documents(data)

        # ✅ Check if docs contain text
        if not docs:
            st.error("❌ No valid text chunks found after splitting. Try different URLs.")
        else:
            # ✅ Create embeddings
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            try:
                vectorindex_hf = FAISS.from_documents(docs, embeddings)
                with open(file_path, "wb") as f:
                    pickle.dump(vectorindex_hf, f)
                st.success("✅ Embeddings and FAISS index successfully created and saved!")

            except Exception as e:
                st.error(f"❌ Embedding creation failed: {str(e)}")

# ✅ Ask questions
query = st.text_input("💬 Ask your question about the articles:")
if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
            chain = RetrievalQAWithSourcesChain.from_llm(
                llm=llm,
                retriever=vectorstore.as_retriever()
            )

            with st.spinner("Running QA chain..."):
                try:
                    result = chain.invoke({"question": query})
                    st.header("🧩 Answer")

                    if not result or "answer" not in result:
                        st.warning("⚠️ No valid response received from Gemini.")
                    else:
                        st.write(result.get("answer", "No answer generated."))

                    sources = result.get("sources")
                    if sources:
                        st.subheader("Sources:")
                        for s in sources.split("\n"):
                            st.write(s)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")


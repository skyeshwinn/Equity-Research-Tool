import os, time
import streamlit as st
from dotenv import load_dotenv

# LangChain v0.2+ imports
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQAWithSourcesChain

load_dotenv()  # expects OPENAI_API_KEY in .env

st.title("New Research Tool")
st.sidebar.title("News Article URLs")

urls = [st.sidebar.text_input(f"URL {i+1}") for i in range(3)]
process_url_clicked = st.sidebar.button("Process URLs")
main_status = st.empty()

STORE_DIR = "faiss_store_openai"  # folder, not .pkl

if process_url_clicked:
    # Filter out blanks to avoid loader errors
    urls = [u.strip() for u in urls if u.strip()]
    if not urls:
        st.error("Please enter at least one valid URL.")
        st.stop()

    # 1) Load data
    main_status.text("Loading data…")
    loader = UnstructuredURLLoader(
        urls=urls,
        headers={"User-Agent": "Mozilla/5.0"}  # some sites block default UA
    )
    docs_raw = loader.load()

    # 2) Split data
    main_status.text("Splitting text…")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", ","],
        chunk_size=1000,
        chunk_overlap=150,
    )
    docs = splitter.split_documents(docs_raw)

    # 3) Embed + build FAISS
    main_status.text("Building vector index…")
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(docs, embeddings)

    # 4) Persist safely (avoid pickle)
    vectorstore.save_local(STORE_DIR)
    main_status.text("Vector index saved.")

st.divider()

# Simple QA box to use the saved index
query = st.text_input("Ask a question about the loaded articles:")
if query:
    # Reload FAISS + build retriever
    embeddings = OpenAIEmbeddings()
    vs = FAISS.load_local(STORE_DIR, embeddings, allow_dangerous_deserialization=True)
    retriever = vs.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=retriever)

    main_status.text("Retrieving & answering…")
    ans = chain.invoke({"question": query})
    main_status.empty()

    st.subheader("Answer")
    st.write(ans.get("answer", "").strip())

    if "sources" in ans and ans["sources"]:
        st.caption(f"Sources: {ans['sources']}")
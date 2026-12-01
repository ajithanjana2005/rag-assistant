
import streamlit as st
import os
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from document_loader import load_document
from text_splitter import split_documents
from embeddings import get_embeddings
from retriever import create_vector_store
from generator import generate_answer

st.set_page_config(
    page_title="RAG Document QA",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Document Question Answering")
st.write("Upload a document and ask questions based on its content.")

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Process Document"):

        with st.spinner("Processing document..."):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            try:
                documents = load_document(temp_path)

                chunks = split_documents(documents)

                embeddings = get_embeddings()

                from langchain_community.vectorstores import FAISS

                vector_store = FAISS.from_documents(
                    chunks,
                    embeddings
                )

                vector_store.save_local("vectorstore")

                st.session_state["processed"] = True

                st.success("Document processed successfully!")

            except Exception as e:
                st.error(f"Error processing document: {e}")

            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

if st.session_state.get("processed", False):

    st.subheader("Ask Your Question")

    question = st.text_input(
        "Enter your question about the document"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Finding relevant information..."):

                try:
                    from retriever import retrieve_documents

                    relevant_docs = retrieve_documents(question)

                    context = "\n\n".join(
                        [doc.page_content for doc in relevant_docs]
                    )

                    answer = generate_answer(question, context)

                    st.subheader("Answer")
                    st.write(answer)

                    with st.expander("View Retrieved Context"):
                        st.write(context)

                except Exception as e:
                    st.error(f"Error generating answer: {e}")

        else:
            st.warning("Please enter a question.")

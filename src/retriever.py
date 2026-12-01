
from langchain_community.vectorstores import FAISS
from embeddings import get_embeddings


def create_vector_store(chunks):
    """
    Create a FAISS vector store from document chunks.
    """
    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vector_store.save_local("vectorstore")

    return vector_store


def load_vector_store():
    """
    Load an existing FAISS vector store.
    """
    embeddings = get_embeddings()

    vector_store = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store


def retrieve_documents(query, k=4):
    """
    Retrieve relevant document chunks.
    """
    vector_store = load_vector_store()

    retriever = vector_store.as_retriever(
        search_kwargs={"k": k}
    )

    return retriever.invoke(query)

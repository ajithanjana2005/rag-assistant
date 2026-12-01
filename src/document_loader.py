
import os
from langchain_community.document_loaders import PyPDFLoader


def load_document(file_path):
    """
    Load an uploaded PDF document using its file path.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError("PDF file not found.")

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    return documents

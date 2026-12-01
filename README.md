# Multilingual Malayalam-English RAG Assistant

An AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG). Upload PDF documents and ask questions about their content using natural language.

Built with Python, LangChain, Google Gemini, FAISS and Streamlit.

## Overview

Finding specific information in lengthy PDF documents can be time-consuming. This project aims to simplify document understanding through an interactive question-answering system.

The application processes uploaded PDF documents, retrieves relevant information using semantic similarity search, and generates context-aware answers using Google Gemini.

## Features

- PDF document upload and text extraction
- Text chunking with overlapping segments
- Semantic embeddings using Google Gemini
- Vector similarity search using FAISS
- Context-aware answer generation using Gemini
- Answers grounded in retrieved document content
- Interactive Streamlit interface
- API error and quota handling

## System Architecture

### Document Processing Pipeline

PDF Upload → Text Extraction → Text Chunking → Embedding Generation → FAISS Vector Store

### Question Answering Pipeline

User Question → Semantic Retrieval → Relevant Context → Gemini LLM → Generated Answer

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini |
| Embeddings | Gemini Embedding Model |
| Framework | LangChain |
| Vector Store | FAISS |
| PDF Processing | PyPDF |
| Version Control | Git and GitHub |

## Project Structure

```text
rag-assistant/
├── src/
│   ├── app.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── generator.py
│   ├── retriever.py
│   └── text_splitter.py
├── documents/
├── vectorstore/
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ajithanjana2005/rag-assistant.git
cd rag-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Never upload your API key to GitHub.

### 5. Run the application

```bash
streamlit run src/app.py
```

## Future Improvements

- Page-level source citations
- Multi-document question answering
- Conversation history
- Retrieval accuracy evaluation
- Improved multilingual retrieval and response evaluation
- Better API quota and error management

## Author

**Anjana Ajith**

B.Tech Computer Science and Engineering – Data Science

Interested in Artificial Intelligence, Machine Learning, Data Science and Generative AI.

## Repository

[GitHub – Multilingual Malayalam-English RAG Assistant](https://github.com/ajithanjana2005/rag-assistant)

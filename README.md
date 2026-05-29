# Local AI RAG Chatbot

A Streamlit app for chatting with local PDF and text documents using LangChain, Ollama, and FAISS.

## Features

- Upload PDF and TXT files.
- Build a local FAISS vector index from uploaded documents.
- Ask questions through a Streamlit chat interface.
- Use local Ollama chat and embedding models.
- View source snippets used to answer each question.

## Tech Stack

- Python
- Streamlit
- LangChain
- Ollama
- FAISS

## Requirements

- Python 3.10 or newer
- Ollama installed and running
- The required Ollama models pulled locally

Default models used by the app:

- `nomic-embed-text` for embeddings
- `llama3.2`, `mistral`, or `llama3.1` for chat

Install Ollama models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

Optional chat models:

```bash
ollama pull mistral
ollama pull llama3.1
```

## Setup

1. Clone the repository:

```bash
git clone <your-repository-url>
cd rag-chatbot
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create an environment file:

```bash
cp .env.example .env
```

The current app runs locally with Ollama and does not require an OpenAI API key.

## Run

Start Ollama in another terminal if it is not already running:

```bash
ollama serve
```

Run the Streamlit app:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal.

## Usage

1. Select a local Ollama chat model from the sidebar.
2. Upload one or more PDF or TXT files.
3. Click **Process Documents**.
4. Ask questions about the uploaded documents.
5. Expand **Sources Used** to inspect retrieved source snippets.

## Project Structure

```text
rag-chatbot/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
└── vector_store/       # Generated locally, not committed
```

## Notes

- `vector_store/` is generated after processing documents and is ignored by Git.
- `.env` is ignored so secrets are not uploaded.
- `venv/` is ignored because dependencies should be installed from `requirements.txt`.

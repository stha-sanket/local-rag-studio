# 🚀 Local RAG Studio

A powerful, privacy-first **Retrieval-Augmented Generation (RAG)** system that allows you to chat with your local documents using LangChain, ChromaDB, and Ollama. This project is designed to run entirely on your local machine, ensuring your data remains private and secure.

## 🛠️ Features

- **Local Execution:** No data leaves your machine. Powered by Ollama.
- **Multi-Format Support:** Ingest and chat with `.pdf`, `.docx`, and `.txt` files.
- **Fast Search:** Uses ChromaDB for efficient vector similarity search.
- **Interactive UI:** Clean and responsive chat interface built with Streamlit.
- **State-of-the-Art Models:** Uses `Llama 3` (via Ollama) and `HuggingFace` embeddings.

## 🏗️ Tech Stack

- **Orchestration:** LangChain
- **UI Framework:** Streamlit
- **Vector Database:** ChromaDB
- **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
- **LLM Engine:** Ollama (Llama 3:8b)

---

## 🚀 Getting Started

### 1. Prerequisites

- **Python 3.9+**
- **Ollama:** [Download and install Ollama](https://ollama.ai/)
- **Llama 3:** Pull the model once Ollama is installed:
  ```bash
  ollama pull llama3:8b
  ```

### 2. Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/your-username/local-rag-studio.git
cd local-rag-studio
pip install -r requirements.txt
```

### 3. Data Preparation

1. Create a folder named `data` in the root directory.
2. Place your documents (`.pdf`, `.docx`, `.txt`) inside the `data` folder.

### 4. Ingestion

Process your documents to create the local vector store:

```bash
python ingestion.py
```
This will create a `chroma_db` directory containing your processed data.

### 5. Running the App

Start the Streamlit interface:

```bash
streamlit run app.py
```

---

## 📂 Project Structure

- `app.py`: The Streamlit web application and RAG logic.
- `ingestion.py`: Script to process documents and populate the vector store.
- `data/`: (User created) Directory for source documents.
- `chroma_db/`: Local vector database storage.
- `requirements.txt`: Project dependencies.

## ⚙️ Configuration

The application is configured to connect to Ollama at `http://localhost:9000` by default. If your Ollama instance is running on a different port or host, update the `base_url` in `app.py`:

```python
llm = ChatOllama(
    model="llama3:8b",
    temperature=0.1,
    base_url="http://localhost:11434" # Default Ollama port
)
```

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).

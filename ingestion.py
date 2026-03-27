import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def ingest_data(data_folder: str = "data", persist_dir: str = "chroma_db"):
    print(f"Starting ingestion from {data_folder}...")
    
    data_path = Path(data_folder)
    if not data_path.exists():
        print(f"Error: {data_folder} folder not found.")
        return

    documents = []
    supported_extensions = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.docx': Docx2txtLoader,
    }

    for file_path in data_path.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            try:
                loader_class = supported_extensions[file_path.suffix.lower()]
                loader = loader_class(str(file_path))
                documents.extend(loader.load())
                print(f"Successfully loaded: {file_path.name}")
            except Exception as e:
                print(f"Error loading {file_path.name}: {e}")

    if not documents:
        print("No documents found to ingest.")
        return

    print(f"Splitting {len(documents)} documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print("Generating embeddings and saving to vector store (this may take a moment)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    # Create and persist the vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    vectorstore.persist()
    
    print(f"✅ Ingestion complete! Vector store saved to {persist_dir}")

if __name__ == "__main__":
    ingest_data()

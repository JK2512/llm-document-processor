# run_ingestion.py

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
import google.generativeai as genai

# Load environment variables from .env file
load_dotenv()

# Configure the Gemini API key
try:
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    print("Successfully configured Gemini API key.")
except KeyError:
    print("Error: GOOGLE_API_KEY not found in environment variables.")
    exit()


# Define paths
DOCUMENTS_PATH = "data/documents"
VECTORSTORE_PATH = "vectorstore"

def main():
    """
    Main function to run the document ingestion process.
    """
    print("Starting document ingestion process...")

    # 1. Load documents from the specified directory
    # Using DirectoryLoader to handle multiple files and types
    print(f"Loading documents from '{DOCUMENTS_PATH}'...")
    loader = DirectoryLoader(DOCUMENTS_PATH, glob="**/*.pdf", loader_cls=PyMuPDFLoader, show_progress=True)
    documents = loader.load()

    if not documents:
        print("No documents found. Please add PDF files to the 'data/documents' directory.")
        return

    print(f"Loaded {len(documents)} document(s).")

    # 2. Split documents into chunks
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    print(f"Split documents into {len(chunks)} chunks.")

    # 3. Generate embeddings and store in ChromaDB
    print("Generating embeddings and creating vector store...")
    
    # Initialize the embedding model
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # Create the vector store from the chunks
    # This will create a 'vectorstore' directory to persist the data
    vector_store = Chroma.from_documents(
        chunks, 
        embedding_model, 
        persist_directory=VECTORSTORE_PATH
    )

    print(f"Successfully created vector store at '{VECTORSTORE_PATH}'.")
    print("Ingestion process complete!")


if __name__ == "__main__":
    main()
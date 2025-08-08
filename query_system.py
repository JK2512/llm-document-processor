import os
from dotenv import load_dotenv
import google.generativeai as genai

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma # This is the older import, still functional
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURATION ---
# Load environment variables from .env file
load_dotenv()

# Configure the Gemini API key
try:
    api_key = os.environ["GOOGLE_API_KEY"]
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set in the environment.")
    genai.configure(api_key=api_key)
    print("Successfully configured Gemini API key.")
except (KeyError, ValueError) as e:
    print(f"Error: {e}")
    print("Please make sure you have a .env file with 'GOOGLE_API_KEY=your_key_here'.")
    exit()

# Define paths
DOCUMENTS_PATH = "data/documents"
VECTORSTORE_PATH = "vectorstore"

# --- CORE FUNCTIONS ---

def get_vector_store():
    """Initializes and returns a Chroma vector store."""
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    if os.path.exists(VECTORSTORE_PATH):
        print(f"Loading existing vector store from '{VECTORSTORE_PATH}'...")
        vector_store = Chroma(
            persist_directory=VECTORSTORE_PATH,
            embedding_function=embedding_model
        )
    else:
        print(f"Vector store not found. Creating a new one at '{VECTORSTORE_PATH}'...")
        loader = DirectoryLoader(DOCUMENTS_PATH, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True, use_multithreading=True)
        documents = loader.load()
        if not documents:
            print(f"No PDF documents found in '{DOCUMENTS_PATH}'. Please add your policy files to continue.")
            exit()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = text_splitter.split_documents(documents)
        print(f"Split documents into {len(chunks)} chunks.")

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=VECTORSTORE_PATH
        )
        print("Successfully created and saved the vector store.")

    return vector_store


def create_query_chain(vector_store):
    """Creates a retrieval-augmented generation (RAG) chain for querying."""

    # *** FINAL CORRECTION ***
    # 1. Using the latest model name: "gemini-1.5-pro-latest"
    # 2. Removed `convert_system_message_to_human=True` as it's deprecated.
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)

    retriever = vector_store.as_retriever()

    prompt_template = """
    You are an expert assistant for analyzing insurance policy documents.
    Your task is to answer the user's question based ONLY on the following context.
    If the context does not contain the answer, state that you cannot find the relevant information in the document.
    Do not make up information. Be concise and directly answer the question.

    CONTEXT:
    {context}

    QUESTION:
    {input}

    ANSWER:
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    return retrieval_chain


def main():
    """Main function to run the query process."""
    vector_store = get_vector_store()
    rag_chain = create_query_chain(vector_store)

    query = "Is knee surgery covered for a 46-year-old male in Pune with a 3-month-old policy?"

    print("\n" + "="*50)
    print(f"Processing Query: '{query}'")
    print("="*50 + "\n")

    result = rag_chain.invoke({"input": query})

    print("\n--- Final Answer ---")
    print(result["answer"])

    print("\n--- Retrieved Context ---")
    for i, doc in enumerate(result["context"]):
        print(f"\n[Context {i+1} - Source: {doc.metadata.get('source', 'N/A')}, Page: {doc.metadata.get('page', 'N/A')}]")
        print(doc.page_content)
    print("\n" + "="*50)


if __name__ == "__main__":
    main()
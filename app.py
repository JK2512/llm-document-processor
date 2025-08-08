import os
import time
import json
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURATION ---
load_dotenv()

# Configure the Gemini API key
try:
    api_key = os.environ["GOOGLE_API_KEY"]
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set in the environment.")
    genai.configure(api_key=api_key)
except (KeyError, ValueError) as e:
    st.error(f"Error configuring Gemini API: {e}")
    st.stop()

# Define paths
DOCUMENTS_PATH = "data/documents"
VECTORSTORE_PATH = "vectorstore"

# Ensure directories exist
os.makedirs(DOCUMENTS_PATH, exist_ok=True)
os.makedirs(VECTORSTORE_PATH, exist_ok=True)


# --- CORE FUNCTIONS (with Streamlit Caching) ---

# This function is cached to avoid re-processing documents on every interaction
@st.cache_resource
def get_vector_store(uploaded_files_names):
    """Initializes and returns a Chroma vector store from uploaded files."""
    st.write(f"Processing {len(uploaded_files_names)} documents...")
    
    # 1. Load documents
    documents = []
    for file_name in uploaded_files_names:
        file_path = os.path.join(DOCUMENTS_PATH, file_name)
        loader = PyPDFLoader(file_path)
        documents.extend(loader.load())
    
    if not documents:
        st.warning("No documents were successfully loaded.")
        return None

    # 2. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    st.write(f"Split documents into {len(chunks)} chunks.")

    # 3. Create and persist the vector store
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=VECTORSTORE_PATH
    )
    st.success("Vector store created successfully!")
    return vector_store

# This function is cached to avoid re-initializing the model and chain on every query
@st.cache_resource
def create_query_chain(_vector_store):
    """Creates a retrieval-augmented generation (RAG) chain for querying."""
    
    # Using the faster, cheaper "flash" model for better interactivity
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)
    
    retriever = _vector_store.as_retriever()
    
    # The prompt now explicitly asks for a JSON output
    prompt_template = """
    You are an expert assistant for analyzing insurance policy documents.
    Your task is to answer the user's question based ONLY on the following context.
    If the context does not contain the answer, state that the information is not found.
    Do not make up information.

    Analyze the user's query and the provided context to determine the approval status.
    Return your response as a JSON object with the following keys: "decision", "amount", "justification".
    - "decision" should be "Approved", "Rejected", or "Information Not Found".
    - "amount" should be the covered amount if specified, otherwise "N/A".
    - "justification" should be a concise explanation referencing the policy context.

    CONTEXT:
    {context}

    QUESTION:
    {input}

    JSON_RESPONSE:
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    return retrieval_chain


# --- STREAMLIT APP UI ---

st.title("📄 LLM Document Processing System")
st.write("Upload your policy documents, and ask a question to get a structured answer.")

# Initialize session state to track if documents are processed
if 'documents_processed' not in st.session_state:
    st.session_state.documents_processed = False

with st.sidebar:
    st.header("Setup")
    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type="pdf",
        accept_multiple_files=True
    )

    if st.button("Process Documents"):
        if uploaded_files:
            # Clear previous files and save new ones
            for f in os.listdir(DOCUMENTS_PATH):
                os.remove(os.path.join(DOCUMENTS_PATH, f))
            
            saved_file_names = []
            for uploaded_file in uploaded_files:
                file_path = os.path.join(DOCUMENTS_PATH, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                saved_file_names.append(uploaded_file.name)
            
            with st.spinner("Processing documents... This may take a moment."):
                vector_store = get_vector_store(saved_file_names)
                if vector_store:
                    st.session_state.documents_processed = True
                    # Clear cache if new files are uploaded to force re-creation of chain
                    st.cache_resource.clear()
        else:
            st.warning("Please upload at least one document.")

if st.session_state.documents_processed:
    st.header("Ask a Question")
    
    # Use a sample query or let the user enter their own
    sample_query = "Is knee surgery covered for a 46-year-old male in Pune with a 3-month-old policy?"
    query = st.text_area("Enter your query here:", value=sample_query, height=100)

    if st.button("Get Answer"):
        if query:
            with st.spinner("Searching for the answer..."):
                # Re-create the vector store and chain using cached functions
                # This will be instant if no new files were uploaded
                vector_store = get_vector_store([f.name for f in uploaded_files])
                rag_chain = create_query_chain(vector_store)
                
                # Invoke the chain
                result = rag_chain.invoke({"input": query})
                
                st.subheader("Results")
                try:
                    # The LLM output is a string, so we parse it as JSON
                    answer_json = json.loads(result["answer"])
                    
                    st.success(f"**Decision:** {answer_json.get('decision', 'N/A')}")
                    st.info(f"**Amount:** {answer_json.get('amount', 'N/A')}")
                    st.info(f"**Justification:** {answer_json.get('justification', 'N/A')}")

                except json.JSONDecodeError:
                    st.error("The model did not return a valid JSON. Displaying raw answer:")
                    st.write(result["answer"])

                # Display the source documents that the LLM used for its answer
                with st.expander("Show Retrieved Context"):
                    for i, doc in enumerate(result["context"]):
                        st.write(f"**Context {i+1} - Source: {doc.metadata.get('source', 'N/A')}, Page: {doc.metadata.get('page', 'N/A')}**")
                        st.write(doc.page_content)
        else:
            st.warning("Please enter a query.")
else:
    st.info("Please upload and process documents in the sidebar to begin.")
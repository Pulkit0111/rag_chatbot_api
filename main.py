"""
PDF RAG Chatbot API
A hybrid RAG system that answers questions from PDF documents with web search fallback.
Implementation based on PRD.md specifications.
"""

import os
import time
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ChromaDB imports
import chromadb

# LangChain imports
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Initialize FastAPI app
app = FastAPI(
    title="PDF RAG Chatbot API",
    description="A hybrid RAG system that answers questions from PDF documents with web search fallback",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response validation
class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    question: str
    answer: str
    source: str  # "pdf" or "web_search"
    chunks_used: int = 3

class UploadResponse(BaseModel):
    message: str
    filename: str
    collection_name: str
    chunks_created: int

# Global variables to store system state
vector_store = None
agent_ready = False
retriever = None
current_collection_name = None

# Initialize AI models and tools
print("🤖 Initializing AI models...")
try:
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tavily_tool = TavilySearch(max_results=3, topic="general")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200
    )
    print("✅ AI models initialized successfully!")
except Exception as e:
    print(f"❌ Error initializing AI models: {e}")
    embedding_model = None
    llm = None
    tavily_tool = None
    text_splitter = None

# Initialize ChromaDB client (local persistent storage)
print("🔗 Setting up local ChromaDB...")
try:
    persist_directory = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    chroma_client = chromadb.PersistentClient(path=persist_directory)
    
    # Test client connection
    chroma_client.heartbeat()
    print(f"✅ ChromaDB initialized at: {persist_directory}")
except Exception as e:
    print(f"❌ ChromaDB initialization failed: {e}")
    chroma_client = None

# Prompt templates for hybrid RAG system
answer_determination_prompt = ChatPromptTemplate.from_template("""
You are an AI assistant tasked with determining if the provided context from a PDF contains sufficient information to answer a user's question.

Context from PDF: {context}

User Question: {question}

First, carefully analyze if the context provides adequate information to answer the question.

If the context contains sufficient information to answer the question, respond with a complete and accurate answer based ONLY on the provided context.

If the context does NOT contain sufficient information to fully answer the question, respond with exactly: "[NEED_WEB_SEARCH]"

Your response:
""")

web_search_prompt = ChatPromptTemplate.from_template("""
You are an AI assistant helping a user with their question.

User Question: {question}

Web Search Results: {web_results}

Using the web search results, provide a comprehensive and accurate answer to the user's question.
Make sure to cite sources from the search results where appropriate.
""")

# Helper functions
def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def create_agent_chains():
    """Create the chains for PDF analysis and web search."""
    if not retriever or not llm or not tavily_tool:
        raise HTTPException(
            status_code=500, 
            detail="System not properly initialized - missing components"
        )
    
    # Chain to determine if PDF has sufficient information
    determination_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | answer_determination_prompt
        | llm
        | StrOutputParser()
    )
    
    # Chain for web search when PDF doesn't have the answer
    web_search_chain = (
        {
            "question": RunnablePassthrough(),
            "web_results": lambda x: tavily_tool.invoke({"query": x})
        }
        | web_search_prompt
        | llm
        | StrOutputParser()
    )
    
    return determination_chain, web_search_chain

def intelligent_agent(question: str) -> tuple[str, str, int]:
    """
    Main intelligent agent that decides between PDF and web search.
    Returns: (answer, source, chunks_used)
    """
    try:
        determination_chain, web_search_chain = create_agent_chains()
        
        # First, check if PDF has the answer
        pdf_response = determination_chain.invoke(question)
        
        # If PDF doesn't have enough info, search the web
        if "[NEED_WEB_SEARCH]" in pdf_response:
            print("🌐 PDF doesn't have sufficient information, searching the web...")
            web_answer = web_search_chain.invoke(question)
            return web_answer, "web_search", 0  # No chunks used for web search
        else:
            print("📄 Answer found in PDF content!")
            return pdf_response, "pdf", 3  # 3 chunks used from PDF retrieval
            
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error processing question: {str(e)}"
        )

# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "PDF RAG Chatbot API",
        "description": "A hybrid RAG system that answers questions from PDF documents with web search fallback",
        "version": "1.0.0",
        "endpoints": {
            "upload": "POST /upload-pdf - Upload and process PDF document",
            "chat": "POST /chat - Ask questions using hybrid RAG approach",
            "health": "GET /health - System health and status check"
        },
        "documentation": "/docs"
    }

@app.post("/upload-pdf", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload and process PDF document.
    Extracts text, creates embeddings, and stores in local ChromaDB.
    """
    global vector_store, agent_ready, retriever, current_collection_name
    
    print(f"📁 Received file upload: {file.filename}")
    
    # Input validation
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=400, 
            detail="Only PDF files are allowed"
        )
    
    # Check system dependencies
    if not chroma_client:
        raise HTTPException(
            status_code=500, 
            detail="ChromaDB not available - check system configuration"
        )
    
    if not all([embedding_model, text_splitter]):
        raise HTTPException(
            status_code=500, 
            detail="AI models not properly initialized - check API keys"
        )
    
    try:
        # Create uploads directory for permanent file storage
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        
        # Save uploaded file permanently in uploads folder
        file_path = uploads_dir / file.filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        print("📖 Extracting text from PDF...")
        # Load and process PDF
        loader = PyMuPDFLoader(str(file_path))
        docs = loader.load()
        
        if not docs:
            raise HTTPException(
                status_code=400, 
                detail="Could not extract text from PDF - file may be corrupted or image-only"
            )
        
        print("✂️ Splitting text into chunks...")
        # Split documents into chunks
        chunks = text_splitter.split_documents(docs)
        
        if not chunks:
            raise HTTPException(
                status_code=400, 
                detail="Could not create text chunks from PDF content"
            )
        
        # Create unique collection name with proper sanitization
        timestamp = int(time.time())
        # ChromaDB collection names must be 3-512 chars, only [a-zA-Z0-9._-], start/end with [a-zA-Z0-9]
        import re
        safe_filename = re.sub(r'[^a-zA-Z0-9._-]', '_', file.filename)  # Replace invalid chars with underscore
        safe_filename = re.sub(r'_+', '_', safe_filename)  # Replace multiple underscores with single
        safe_filename = safe_filename.strip('_')  # Remove leading/trailing underscores
        collection_name = f"pdf_{safe_filename}_{timestamp}"
        
        # Ensure collection name starts and ends with alphanumeric character
        collection_name = re.sub(r'^[^a-zA-Z0-9]+', '', collection_name)  # Remove non-alphanumeric from start
        collection_name = re.sub(r'[^a-zA-Z0-9]+$', '', collection_name)  # Remove non-alphanumeric from end
        
        # Ensure minimum length of 3 characters
        if len(collection_name) < 3:
            collection_name = f"pdf_doc_{timestamp}"
        
        print("🧠 Creating embeddings and storing in ChromaDB...")
        # Create vector store using LangChain Chroma integration
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db"),
            collection_name=collection_name
        )
        
        # Create retriever for similarity search
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        
        # Update system state
        current_collection_name = collection_name
        agent_ready = True
        
        print(f"✅ Successfully processed {file.filename}!")
        
        return UploadResponse(
            message=f"PDF processed successfully! Created {len(chunks)} chunks.",
            filename=file.filename,
            collection_name=collection_name,
            chunks_created=len(chunks)
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        # Note: File is kept in uploads folder even on processing errors
        raise HTTPException(
            status_code=500, 
            detail=f"Error processing PDF: {str(e)}"
        )

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Answer questions using hybrid RAG approach.
    First checks PDF content, falls back to web search if needed.
    """
    print(f"💬 Received question: {request.question}")
    
    # Validate system state
    if not agent_ready:
        raise HTTPException(
            status_code=400, 
            detail="No PDF has been uploaded and processed yet. Please upload a PDF first using /upload-pdf"
        )
    
    # Validate input
    if not request.question or not request.question.strip():
        raise HTTPException(
            status_code=400, 
            detail="Question cannot be empty"
        )
    
    try:
        # Get answer from intelligent agent
        answer, source, chunks_used = intelligent_agent(request.question.strip())
        
        return ChatResponse(
            question=request.question,
            answer=answer,
            source=source,
            chunks_used=chunks_used
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error processing chat request: {str(e)}"
        )
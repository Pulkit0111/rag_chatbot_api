# 🤖 PDF RAG Chatbot API

A beginner-friendly hybrid RAG (Retrieval-Augmented Generation) system that intelligently answers questions by first searching uploaded PDF documents and falling back to web search when needed.

## 🎯 What This Does

1. **Upload a PDF** → System reads and understands your document
2. **Ask Questions** → First checks your PDF for answers
3. **Smart Fallback** → If PDF doesn't have the answer, searches the web
4. **Get Responses** → Returns helpful answers with source indication

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Virtual environment (already created at `./.venv`)

### 1. Activate Virtual Environment
```bash
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Set Up Environment Variables
Your `.env` file is already configured with:
- `OPENAI_API_KEY` - For AI chat and embeddings
- `TAVILY_API_KEY` - For web search fallback

### 4. Run the Server
```bash
python main.py
```

The server will start at: **http://localhost:8000**

## 📋 API Endpoints

### 1. **GET** `/health`
Check if the system is working
```bash
curl http://localhost:8000/health
```

### 2. **POST** `/upload-pdf`
Upload your PDF document
```bash
curl -X POST "http://localhost:8000/upload-pdf" \
     -F "file=@your_document.pdf"
```

### 3. **POST** `/chat`
Ask questions about your PDF
```bash
curl -X POST "http://localhost:8000/chat" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is this document about?"}'
```

## 🌐 Interactive Documentation

Visit **http://localhost:8000/docs** for:
- Interactive API testing
- Detailed endpoint documentation
- Request/response examples

## 🧠 How It Works

```
Your Question
     ↓
📄 Search PDF First
     ↓
Found Answer? → YES → Return PDF Answer
     ↓
    NO
     ↓
🌐 Search Web → Return Web Answer
```

## 🔧 Project Structure

```
rag_chatbot_api/
├── main.py              # FastAPI application
├── requirements.txt     # Python dependencies
├── .env                # API keys (configured)
├── PRD.md              # Product requirements
├── README.md           # This file
├── .venv/              # Virtual environment
└── chroma_db/          # Local vector storage (created automatically)
```

## 🛠️ Technologies Used

- **FastAPI** - Modern web framework for APIs
- **ChromaDB** - Local vector database for document embeddings
- **LangChain** - Framework for AI applications
- **OpenAI** - GPT-4o-mini for chat + text-embedding-3-large
- **Tavily** - Web search for fallback answers
- **PyMuPDF** - PDF text extraction

## 🧪 Testing the System

### Step 1: Check Health
```bash
curl http://localhost:8000/health
```
Expected response: `{"status": "healthy", "agent_ready": false, ...}`

### Step 2: Upload a PDF
```bash
curl -X POST "http://localhost:8000/upload-pdf" \
     -F "file=@sample.pdf"
```
Expected response: `{"message": "PDF processed successfully!", ...}`

### Step 3: Ask Questions
```bash
curl -X POST "http://localhost:8000/chat" \
     -H "Content-Type: application/json" \
     -d '{"question": "Summarize the main points"}'
```

## 📊 Response Examples

### PDF Upload Response
```json
{
  "message": "PDF processed successfully! Created 25 chunks.",
  "filename": "document.pdf",
  "collection_name": "pdf_document_pdf_1704067200",
  "chunks_created": 25
}
```

### Chat Response (PDF Source)
```json
{
  "question": "What is AI?",
  "answer": "According to the document, AI is...",
  "source": "pdf",
  "chunks_used": 3
}
```

### Chat Response (Web Source)
```json
{
  "question": "What's the latest AI news?",
  "answer": "Based on web search results...",
  "source": "web_search",
  "chunks_used": 3
}
```

## ❓ Troubleshooting

### "ChromaDB not available"
- Check if virtual environment is activated
- Ensure all dependencies are installed

### "AI models not properly initialized"
- Verify your `OPENAI_API_KEY` in `.env`
- Check if the API key has sufficient credits

### "Could not extract text from PDF"
- Ensure PDF contains readable text (not just images)
- Try a different PDF file

### "No PDF has been uploaded"
- Upload a PDF using `/upload-pdf` before asking questions

## 🎓 Example Usage Flow

1. **Start the server**: `python main.py`
2. **Check health**: Visit `http://localhost:8000/health`
3. **Upload PDF**: Use `/upload-pdf` endpoint
4. **Ask about PDF**: "What are the main topics discussed?"
   - Response: Answer from PDF content
5. **Ask general question**: "What's the latest news on this topic?"
   - Response: Answer from web search

## 🔒 Data Storage

- **Local Storage**: All embeddings stored in `./chroma_db/` directory
- **Persistent**: Data survives server restarts
- **Privacy**: All processing happens locally (except API calls)

## 🚀 Production Notes

For production deployment:
- Configure CORS settings appropriately
- Add authentication if needed
- Set up proper logging
- Use environment-specific configurations
- Consider rate limiting

## 📚 Learning Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [OpenAI API Documentation](https://platform.openai.com/docs)

---

**Happy coding!** 🎉

For questions or issues, check the console output for detailed error messages.

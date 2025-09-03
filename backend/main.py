import os
import uuid
import aiofiles
import requests
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from pypdf import PdfReader


load_dotenv()

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


PDF_STORE = {}


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("❌ GEMINI_API_KEY not found in .env file")

GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"
)


def query_gemini_api(prompt: str) -> str:
    """Send a prompt to Gemini API and return the response text"""
    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(GEMINI_API_URL, headers=headers, json=payload)
    response.raise_for_status()
    result = response.json()
    try:
        return result["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return "⚠️ Unexpected Gemini response format."


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF, extract its text, and store in memory"""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")

    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.pdf")

    async with aiofiles.open(file_path, "wb") as out_file:
        content = await file.read()
        await out_file.write(content)

    
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted

    PDF_STORE[file_id] = text
    return {"file_id": file_id, "message": "✅ File uploaded successfully"}


@app.post("/ask")
async def ask_question(question: str = Form(...), file_id: str = Form(...)):
    """Ask a question based on an uploaded PDF's content"""
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if file_id not in PDF_STORE:
        raise HTTPException(status_code=404, detail="File not found")

    context = PDF_STORE[file_id]
    prompt = (
        f"Answer the following question based only on this PDF content:\n\n"
        f"{context}\n\n"
        f"Question: {question}"
    )

    try:
        answer = query_gemini_api(prompt)
        return {"answer": answer}
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"Gemini API error: {e}")

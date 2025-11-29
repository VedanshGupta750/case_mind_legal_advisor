from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request, HTTPException, BackgroundTasks, UploadFile, File, Depends, Header, Form, Body
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List
import asyncio
import shortuuid
import jwt
from datetime import datetime, timedelta
from passlib.hash import pbkdf2_sha256
from io import BytesIO
from pypdf import PdfReader
import os
import traceback
import json

from chat_logic import stream_chat_response
from reflexion_graph_stream import stream_reflexion_graph
from mongo_client import (
    save_conversation_to_mongo,
    get_conversation_from_mongo,
    users_collection,
    conversations_collection,
    cases_collection
)
from chains import lawyer_summarize_case_facts

SESSION_STORE = {}

JWT_SECRET = os.getenv("JWT_SECRET_KEY", "your-secret-key-change-this-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_DAYS = 30

app = FastAPI(title="CaseMind Legal API")

allowed_origins = [
    "http://localhost:3000",
    "http://localhost:5173",
    "https://preview--ask-lawyer-ai-11.lovable.app",
    "https://ask-lawyer-ai-11.lovable.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)

# ============= AUTH HELPERS =============

def create_jwt_token(user_id: str, email: str) -> str:
    payload = {
        "user_id": user_id,
        "email": email,
        "exp": datetime.utcnow() + timedelta(days=JWT_EXPIRATION_DAYS)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def verify_jwt_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

def hash_password(password: str) -> str:
    return pbkdf2_sha256.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pbkdf2_sha256.verify(plain_password, hashed_password)

async def get_current_user(authorization: Optional[str] = Header(None)) -> Optional[dict]:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.split(" ")[1]
    try:
        return verify_jwt_token(token)
    except:
        return None

# ============= ROUTES =============

@app.get("/")
async def root():
    return {"status": "running", "service": "CaseMind Legal API"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}

@app.post("/register")
async def register(request: Request):
    try:
        body = await request.json()
        email = body.get("email", "").strip().lower()
        password = body.get("password", "")
        
        if not email or not password:
            raise HTTPException(status_code=400, detail="Email and password are required")
        if len(password) < 6:
            raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
        if len(password.encode('utf-8')) > 72:
            password = password.encode('utf-8')[:72].decode('utf-8', errors='ignore')
        
        if users_collection.find_one({"email": email}):
            raise HTTPException(status_code=400, detail="Email already registered")
        
        user_id = str(shortuuid.uuid())
        users_collection.insert_one({
            "_id": user_id,
            "email": email,
            "password_hash": hash_password(password),
            "created_at": datetime.utcnow().isoformat()
        })
        
        return {"token": create_jwt_token(user_id, email), "userId": user_id, "email": email}
    except HTTPException: raise
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.post("/login")
async def login(request: Request):
    try:
        body = await request.json()
        email = body.get("email", "").strip().lower()
        password = body.get("password", "")
        
        if not email or not password:
            raise HTTPException(status_code=400, detail="Required fields missing")
            
        if len(password.encode('utf-8')) > 72:
            password = password.encode('utf-8')[:72].decode('utf-8', errors='ignore')
        
        user = users_collection.find_one({"email": email})
        if not user or not verify_password(password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid credentials")
        
        return {"token": create_jwt_token(user["_id"], user["email"]), "userId": user["_id"], "email": user["email"]}
    except HTTPException: raise
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

# ============= CASE MANAGEMENT ROUTES =============

@app.post("/cases")
async def create_case(request: Request, current_user: dict = Depends(get_current_user)):
    """Create a new Case"""
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    try:
        body = await request.json()
        case_id = str(shortuuid.uuid())
        case_doc = {
            "_id": case_id,
            "user_id": current_user["user_id"],
            "title": body.get("title", "Untitled Case"),
            "client_name": body.get("client_name", ""),
            "description": body.get("description", ""),
            "created_at": datetime.utcnow().isoformat()
        }
        cases_collection.insert_one(case_doc)
        return {"case_id": case_id, "message": "Case created successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/cases")
async def get_cases(current_user: dict = Depends(get_current_user)):
    """Get all Cases for user"""
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    try:
        cases = list(cases_collection.find({"user_id": current_user["user_id"]}).sort("created_at", -1))
        return {"cases": cases}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/cases/{case_id}/hearings")
async def get_hearings_for_case(case_id: str, current_user: dict = Depends(get_current_user)):
    """Get all Hearings (conversations) for a specific Case"""
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
        
    try:
        hearings = list(conversations_collection.find({"case_id": case_id, "user_id": current_user["user_id"]}).sort("created_at", -1))
        
        formatted_hearings = []
        for h in hearings:
            formatted_hearings.append({
                "hearing_id": h["_id"],
                "hearing_date": h.get("hearing_date", "Unknown Date"),
                "created_at": h.get("created_at"),
                "summary": h.get("summary", "")
            })
        return {"hearings": formatted_hearings}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/hearings/{hearing_id}")
async def get_hearing_details(hearing_id: str, current_user: dict = Depends(get_current_user)):
    """Get specific hearing details (Directive + Chat History)"""
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
        
    conversation = get_conversation_from_mongo(hearing_id)
    if not conversation or conversation.get("user_id") != current_user["user_id"]:
        raise HTTPException(status_code=404, detail="Hearing not found")
        
    return {
        "hearing_id": conversation["_id"],
        "full_directive": conversation.get("full_directive", ""),
        "chat_history": conversation.get("history", []),
        "case_facts": conversation.get("case_facts", "")
    }

@app.post("/generate_directive")
async def generate_directive(
    case_file: Optional[UploadFile] = File(None),
    case_description: Optional[str] = Form(None),
    first_instruction: Optional[str] = Form(None),
    case_id: str = Form(...), 
    hearing_date: str = Form(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    current_user: Optional[dict] = Depends(get_current_user)
):
    """Generate Directive for a specific Hearing within a Case"""
    try:
        required_env_vars = ["GOOGLE_API_KEY", "MONGO_URI"]
        if any(not os.getenv(v) for v in required_env_vars):
            raise HTTPException(status_code=500, detail="Server config error")

        # Process File
        raw_file_content = ""
        filename = None
        if case_file:
            filename = case_file.filename
            file_bytes = await case_file.read()
            if case_file.content_type == 'application/pdf':
                try:
                    reader = PdfReader(BytesIO(file_bytes))
                    raw_file_content = "\n".join([p.extract_text() for p in reader.pages if p.extract_text()])
                except Exception: raise HTTPException(status_code=400, detail="PDF extraction failed")
            elif case_file.content_type in ['text/plain', 'application/json', 'text/csv']:
                raw_file_content = file_bytes.decode("utf-8")
            else:
                raise HTTPException(status_code=400, detail="Unsupported file type")

        combined_content = (raw_file_content + "\n\n" + (case_description or "")).strip()
        if not combined_content:
            raise HTTPException(status_code=400, detail="No case info provided")

        # Summarize
        case_facts = combined_content
        needs_summarization = len(combined_content) > 5000
        if needs_summarization:
            try:
                case_facts = await lawyer_summarize_case_facts(combined_content)
            except:
                case_facts = combined_content[:5000]

        # Init Session
        conversation_id = str(shortuuid.uuid())
        user_id = current_user["user_id"] if current_user else None
        
        session_data = {
            "_id": conversation_id,
            "user_id": user_id,
            "case_id": case_id,
            "hearing_date": hearing_date,
            "case_facts": case_facts,
            "original_filename": filename,
            "first_instruction": first_instruction,
            "created_at": datetime.utcnow().isoformat(),
            "history": [],
            "summary": case_facts[:200] + "..." if len(case_facts) > 200 else case_facts
        }
        
        SESSION_STORE[conversation_id] = session_data
        background_tasks.add_task(save_conversation_to_mongo, session_data)

        async def event_stream():
            full_directive_accumulator = []
            try:
                yield f"data: [ID: {conversation_id}]\n\n"
                yield f"data: [STATUS] Processing for Hearing Date: {hearing_date}\n\n"
                
                async for chunk in stream_reflexion_graph(case_facts):
                    full_directive_accumulator.append(chunk)
                    yield f"data: {chunk}\n\n"
                    await asyncio.sleep(0)
                
                # Save complete directive to Mongo
                full_text = "".join(full_directive_accumulator)
                session_data["full_directive"] = full_text
                save_conversation_to_mongo(session_data)
                
                yield "data: [DONE]\n\n"
            except Exception as e:
                print(f"Streaming error: {e}")
                yield f"data: [ERROR] {str(e)}\n\n"
        
        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
    
    except HTTPException: raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(request: Request, background_tasks: BackgroundTasks, current_user: Optional[dict] = Depends(get_current_user)):
    try:
        body = await request.json()
        query = body.get("query", "").strip()
        conversation_id = body.get("conversation_id", "").strip()
        
        if not query or not conversation_id:
            raise HTTPException(status_code=400, detail="Query and conversation_id required")
        
        async def event_stream():
            try:
                async for chunk in stream_chat_response(query, conversation_id, SESSION_STORE, background_tasks):
                    yield f"data: {chunk}\n\n"
                    await asyncio.sleep(0)
                yield "data: [DONE]\n\n"
            except Exception as e:
                yield f"data: [ERROR] {str(e)}\n\n"
        
        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
        
    except HTTPException: raise
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

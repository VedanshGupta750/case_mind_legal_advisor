from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request, HTTPException, BackgroundTasks, UploadFile, File, Depends, Header, Form
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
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
import logging
import functools
from asyncio import get_running_loop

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

# ===============================================================
# GLOBALS & SETUP
# ===============================================================

SESSION_STORE = {}

JWT_SECRET = os.getenv("JWT_SECRET_KEY")
if not JWT_SECRET:
    raise RuntimeError("ERROR: JWT_SECRET_KEY must be set in the environment!")

JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_DAYS = 30

app = FastAPI(title="CaseMind Legal API")

# CORS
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
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===============================================================
# HELPERS
# ===============================================================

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
        raise HTTPException(401, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token")
    except Exception:
        raise HTTPException(401, "Invalid token")

def hash_password(password: str) -> str:
    return pbkdf2_sha256.hash(password)

def verify_password(plain: str, hashed: str) -> bool:
    return pbkdf2_sha256.verify(plain, hashed)

async def get_current_user(authorization: Optional[str] = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.split(" ")[1]
    return verify_jwt_token(token)

# Mongo → JSON safe conversion
from bson import ObjectId
def serialize_doc(doc):
    if doc is None:
        return None
    out = {}
    for k, v in doc.items():
        if isinstance(v, ObjectId):
            out[k] = str(v)
        elif isinstance(v, datetime):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out

# ===============================================================
# AUTH ROUTES
# ===============================================================

@app.post("/register")
async def register(request: Request):
    body = await request.json()
    email = body.get("email", "").lower()
    password = body.get("password", "")

    if not email or not password:
        raise HTTPException(400, "Missing fields")

    if users_collection and users_collection.find_one({"email": email}):
        raise HTTPException(400, "Email already exists")

    user_id = str(shortuuid.uuid())
    if users_collection:
        users_collection.insert_one({
            "_id": user_id,
            "email": email,
            "password_hash": hash_password(password),
            "created_at": datetime.utcnow().isoformat()
        })

    return {
        "token": create_jwt_token(user_id, email),
        "userId": user_id,
        "email": email
    }

@app.post("/login")
async def login(request: Request):
    body = await request.json()
    email = body.get("email", "").lower()
    password = body.get("password", "")

    user = users_collection.find_one({"email": email}) if users_collection else None
    if not user or not verify_password(password, user["password_hash"]):
        raise HTTPException(401, "Invalid credentials")

    return {
        "token": create_jwt_token(user["_id"], user["email"]),
        "userId": user["_id"],
        "email": user["email"]
    }

# ===============================================================
# CASE MANAGEMENT
# ===============================================================

@app.post("/cases")
async def create_case(request: Request, current_user=Depends(get_current_user)):
    if not current_user:
        raise HTTPException(401, "Unauthorized")

    body = await request.json()
    case_id = str(shortuuid.uuid())

    doc = {
        "_id": case_id,
        "user_id": current_user["user_id"],
        "title": body.get("title", "Untitled Case"),
        "client_name": body.get("client_name", ""),
        "case_number": body.get("case_number", ""),
        "court_name": body.get("court_name", ""),
        "status": "Pending",
        "created_at": datetime.utcnow().isoformat()
    }

    if cases_collection:
        cases_collection.insert_one(doc)

    return {"case_id": case_id, "message": "Case created"}

@app.get("/cases")
async def get_cases(current_user=Depends(get_current_user)):
    if not current_user:
        raise HTTPException(401, "Unauthorized")

    cases = []
    if cases_collection:
        docs = cases_collection.find({"user_id": current_user["user_id"]}).sort("created_at", -1)
        cases = [serialize_doc(d) for d in docs]

    return {"cases": cases}

@app.get("/cases/{case_id}/hearings")
async def get_hearings(case_id: str, current_user=Depends(get_current_user)):
    if not current_user:
        raise HTTPException(401, "Unauthorized")

    hearings = []
    if conversations_collection:
        docs = conversations_collection.find({
            "case_id": case_id,
            "user_id": current_user["user_id"]
        }).sort("created_at", -1)
        hearings = [serialize_doc(d) for d in docs]

    return {"hearings": hearings}

@app.get("/hearings/{hearing_id}")
async def get_hearing(hearing_id: str, current_user=Depends(get_current_user)):
    if not current_user:
        raise HTTPException(401, "Unauthorized")

    hearing = get_conversation_from_mongo(hearing_id)
    if not hearing or hearing.get("user_id") != current_user["user_id"]:
        raise HTTPException(404, "Hearing not found")

    return serialize_doc(hearing)

# ===============================================================
# DIRECTIVE GENERATION
# ===============================================================

@app.post("/generate_directive")
async def generate_directive(
    case_file: Optional[UploadFile] = File(None),
    case_description: Optional[str] = Form(None),
    case_id: str = Form(...),
    hearing_date: str = Form(...),
    first_instruction: Optional[str] = Form(None),
    background_tasks: BackgroundTasks,  # FIXED: declare type, no Depends()
    current_user=Depends(get_current_user)
):
    try:
        if not current_user:
            raise HTTPException(401, "Unauthorized")

        # -------------------------------
        # Extract content (PDF or text)
        # -------------------------------
        raw_content = ""
        filename = None

        if case_file:
            filename = case_file.filename
            content = await case_file.read()

            if case_file.content_type == "application/pdf":
                try:
                    reader = PdfReader(BytesIO(content))
                    raw_content = "\n".join(
                        [p.extract_text() for p in reader.pages if p.extract_text()]
                    )
                except:
                    raw_content = ""
            else:
                raw_content = content.decode("utf-8", errors="ignore")

        combined_content = (raw_content + "\n\n" + (case_description or "")).strip()
        if not combined_content:
            raise HTTPException(400, "No content provided")

        # -------------------------------
        # Summarization (if large)
        # -------------------------------
        case_facts = combined_content
        if len(combined_content) > 5000:
            try:
                case_facts = await lawyer_summarize_case_facts(combined_content)
            except:
                case_facts = combined_content[:5000]

        # -------------------------------
        # Create conversation
        # -------------------------------
        conversation_id = str(shortuuid.uuid())
        user_id = current_user["user_id"]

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
            "summary": case_facts[:200] + "..."
        }

        SESSION_STORE[conversation_id] = session_data
        background_tasks.add_task(save_conversation_to_mongo, session_data)

        # -------------------------------
        # Update parent case
        # -------------------------------
        if cases_collection:
            cases_collection.update_one(
                {"_id": case_id},
                {"$set": {
                    "last_hearing_date": hearing_date,
                    "case_facts": case_facts,
                    "updated_at": datetime.utcnow().isoformat()
                }}
            )

        # -------------------------------
        # SSE stream
        # -------------------------------
        async def event_stream():
            try:
                yield f"data: [ID: {conversation_id}]\n\n"
                yield f"data: [SUMMARIZED_FACTS_BEGIN] {case_facts.replace(chr(10), ' ')}\n\n"

                accumulated = []
                async for chunk in stream_reflexion_graph(case_facts):
                    accumulated.append(chunk)
                    yield f"data: {chunk}\n\n"
                    await asyncio.sleep(0)

                session_data["full_directive"] = "".join(accumulated)
                background_tasks.add_task(save_conversation_to_mongo, session_data)

                yield "data: [DONE]\n\n"

            except Exception as e:
                yield f"data: [ERROR] {str(e)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))

# ===============================================================
# CHAT STREAM
# ===============================================================

@app.post("/chat")
async def chat(request: Request, background_tasks: BackgroundTasks):
    body = await request.json()
    query = body.get("query")
    cid = body.get("conversation_id")

    async def stream():
        try:
            async for chunk in stream_chat_response(query, cid, SESSION_STORE, background_tasks):
                yield f"data: {chunk}\n\n"
                await asyncio.sleep(0)
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# ===============================================================
# MAIN
# ===============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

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

# CORS
allowed_origins = [
    "http://localhost:8080",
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

# ... (Auth Helpers & Routes) ...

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
    except:
        raise HTTPException(status_code=401, detail="Invalid token")

def hash_password(password: str) -> str:
    return pbkdf2_sha256.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pbkdf2_sha256.verify(plain_password, hashed_password)

async def get_current_user(authorization: Optional[str] = Header(None)) -> Optional[dict]:
    if not authorization or not authorization.startswith("Bearer "):
        return None
    try:
        return verify_jwt_token(authorization.split(" ")[1])
    except:
        return None

@app.post("/register")
async def register(request: Request):
    body = await request.json()
    email = body.get("email", "").lower()
    password = body.get("password", "")
    if not email or not password: raise HTTPException(400, "Missing fields")
    if users_collection is not None and users_collection.find_one({"email": email}): 
        raise HTTPException(400, "Email exists")
    
    user_id = str(shortuuid.uuid())
    if users_collection is not None:
        users_collection.insert_one({
            "_id": user_id, "email": email, 
            "password_hash": hash_password(password), 
            "created_at": datetime.utcnow().isoformat()
        })
    return {"token": create_jwt_token(user_id, email), "userId": user_id, "email": email}

@app.delete("/cases/{case_id}")
async def delete_case(case_id: str, current_user: dict = Depends(get_current_user)):
    """
    Delete a specific Case and all its associated Hearings (Conversations).
    """
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    # 1. Verify Case Ownership
    if cases_collection is None:
        raise HTTPException(status_code=500, detail="Database not connected")
        
    case = cases_collection.find_one({
        "_id": case_id, 
        "user_id": current_user["user_id"]
    })
    
    if not case:
        raise HTTPException(status_code=404, detail="Case not found or unauthorized")
        
    try:
        # 2. Delete the Case Document
        cases_collection.delete_one({"_id": case_id})
        
        # 3. Cascading Delete: Remove all Hearings linked to this Case
        if conversations_collection is not None:
            result = conversations_collection.delete_many({"case_id": case_id})
            print(f"🗑️ Deleted case {case_id} and {result.deleted_count} linked hearings.")
            
        return {
            "message": "Case and all associated hearings deleted successfully",
            "deleted_case_id": case_id
        }
    except Exception as e:
        print(f"❌ Error deleting case: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/hearings/{hearing_id}")
async def delete_hearing(hearing_id: str, current_user: dict = Depends(get_current_user)):
    """
    Delete a single Hearing (Conversation).
    """
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
        
    if conversations_collection is None:
        raise HTTPException(status_code=500, detail="Database not connected")

    # 1. Verify Hearing Ownership
    hearing = conversations_collection.find_one({
        "_id": hearing_id, 
        "user_id": current_user["user_id"]
    })
    
    if not hearing:
        raise HTTPException(status_code=404, detail="Hearing not found or unauthorized")

    try:
        # 2. Delete the Hearing Document
        conversations_collection.delete_one({"_id": hearing_id})
        print(f"🗑️ Deleted hearing {hearing_id}")
        
        return {
            "message": "Hearing deleted successfully",
            "deleted_hearing_id": hearing_id
        }
    except Exception as e:
        print(f"❌ Error deleting hearing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/login")
async def login(request: Request):
    body = await request.json()
    email = body.get("email", "").lower()
    user = None
    if users_collection is not None:
        user = users_collection.find_one({"email": email})
    
    if not user or not verify_password(body.get("password", ""), user["password_hash"]):
        raise HTTPException(401, "Invalid credentials")
    return {"token": create_jwt_token(user["_id"], user["email"]), "userId": user["_id"], "email": user["email"]}

# ================= CASE MANAGEMENT =================

@app.post("/cases")
async def create_case(request: Request, current_user: dict = Depends(get_current_user)):
    """Create a new parent Case"""
    if not current_user: raise HTTPException(401, "Unauthorized")
    
    body = await request.json()
    case_id = str(shortuuid.uuid())
    
    case_doc = {
        "_id": case_id,
        "user_id": current_user["user_id"],
        "title": body.get("title", "Untitled Case"),
        "client_name": body.get("client_name", ""),
        "case_number": body.get("case_number", ""),
        "court_name": body.get("court_name", ""),
        "status": "Pending",
        "created_at": datetime.utcnow().isoformat()
    }
    
    if cases_collection is not None:
        cases_collection.insert_one(case_doc)
    
    return {"case_id": case_id, "message": "Case created"}

@app.get("/cases")
async def get_cases(current_user: dict = Depends(get_current_user)):
    """Get all cases for the dashboard"""
    if not current_user: raise HTTPException(401, "Unauthorized")
    
    user_cases = []
    if cases_collection is not None:
        user_cases = list(cases_collection.find({"user_id": current_user["user_id"]}).sort("created_at", -1))
    return {"cases": user_cases}

@app.get("/cases/{case_id}/hearings")
async def get_hearings(case_id: str, current_user: dict = Depends(get_current_user)):
    """Get all hearings (conversations) for a case"""
    if not current_user: raise HTTPException(401, "Unauthorized")
    
    hearings = []
    if conversations_collection is not None:
        hearings = list(conversations_collection.find({
            "case_id": case_id, 
            "user_id": current_user["user_id"]
        }).sort("created_at", -1))
    
    return {"hearings": hearings}

@app.get("/hearings/{hearing_id}")
async def get_hearing(hearing_id: str, current_user: dict = Depends(get_current_user)):
    """Get full details of a specific hearing/directive"""
    if not current_user: raise HTTPException(401, "Unauthorized")
    
    hearing = get_conversation_from_mongo(hearing_id)
    if not hearing or hearing.get("user_id") != current_user["user_id"]:
        raise HTTPException(404, "Hearing not found")
        
    return hearing

# ================= DIRECTIVE GENERATION =================

@app.post("/generate_directive")
async def generate_directive(
    background_tasks: BackgroundTasks,    # ✅ MOVED FIRST (Non-default argument)
    case_id: str = Form(...),             # REQUIRED (Default value syntactically)
    hearing_date: str = Form(...),        # REQUIRED
    case_file: Optional[UploadFile] = File(None),
    case_description: Optional[str] = Form(None),
    first_instruction: Optional[str] = Form(None),
    current_user: Optional[dict] = Depends(get_current_user)
):
    try:
        # 1. Process Content
        raw_content = ""
        filename = None
        if case_file:
            filename = case_file.filename
            content = await case_file.read()
            if case_file.content_type == 'application/pdf':
                try:
                    reader = PdfReader(BytesIO(content))
                    raw_content = "\n".join([p.extract_text() for p in reader.pages if p.extract_text()])
                except: pass
            else:
                raw_content = content.decode("utf-8", errors="ignore")
        
        combined_content = (raw_content + "\n\n" + (case_description or "")).strip()
        if not combined_content: raise HTTPException(400, "No content provided")

        # 2. Summarize if needed
        case_facts = combined_content
        if len(combined_content) > 5000:
            try:
                case_facts = await lawyer_summarize_case_facts(combined_content)
            except:
                case_facts = combined_content[:5000]

        # 3. Create Conversation Record (Hearing)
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
            "summary": case_facts[:200] + "..."
        }
        
        SESSION_STORE[conversation_id] = session_data
        background_tasks.add_task(save_conversation_to_mongo, session_data)
        
        # 4. Update Parent Case
        # ✅ PRESERVED FIX: check if collection is not None
        if user_id and cases_collection is not None:
             cases_collection.update_one(
                {"_id": case_id},
                {"$set": {
                    "last_hearing_date": hearing_date,
                    "case_facts": case_facts,
                    "updated_at": datetime.utcnow().isoformat()
                }}
            )

        # 5. Stream Response
        async def event_stream():
            try:
                yield f"data: [ID: {conversation_id}]\n\n"
                yield f"data: [SUMMARIZED_FACTS_BEGIN] {case_facts.replace(chr(10), ' ')}\n\n"
                
                accumulated_directive = []
                async for chunk in stream_reflexion_graph(case_facts):
                    accumulated_directive.append(chunk)
                    yield f"data: {chunk}\n\n"
                    await asyncio.sleep(0)
                
                # Save full directive
                session_data["full_directive"] = "".join(accumulated_directive)
                save_conversation_to_mongo(session_data)
                
                yield "data: [DONE]\n\n"
            except Exception as e:
                yield f"data: [ERROR] {str(e)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))



@app.post("/chat")
async def chat(request: Request, background_tasks: BackgroundTasks):
    body = await request.json()
    query = body.get("query")
    cid = body.get("conversation_id")
    
    async def stream():
        try:
            # The chunks already have escaped newlines (\\n) from chat_logic
            async for chunk in stream_chat_response(query, cid, SESSION_STORE, background_tasks):
                yield f"data: {chunk}\n\n"
                await asyncio.sleep(0)
            yield "data: [DONE]\n\n"
        except Exception as e:
             yield f"data: [ERROR] {str(e)}\n\n"
             
    return StreamingResponse(stream(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

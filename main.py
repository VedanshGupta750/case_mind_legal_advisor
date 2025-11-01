from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request, HTTPException, BackgroundTasks, UploadFile, File, Depends, Header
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

from chat_logic import stream_chat_response
from reflexion_graph_stream import stream_reflexion_graph
from mongo_client import (
    save_conversation_to_mongo,
    get_conversation_from_mongo,
    users_collection,
    conversations_collection
)
from chains import lawyer_summarize_case_facts

SESSION_STORE = {}

# JWT Configuration
JWT_SECRET = os.getenv("JWT_SECRET_KEY", "your-secret-key-change-this-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_DAYS = 30

app = FastAPI(title="CaseMind Legal API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============= AUTH HELPERS =============

def create_jwt_token(user_id: str, email: str) -> str:
    """Create JWT token for authenticated user"""
    payload = {
        "user_id": user_id,
        "email": email,
        "exp": datetime.utcnow() + timedelta(days=JWT_EXPIRATION_DAYS)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def verify_jwt_token(token: str) -> dict:
    """Verify JWT token and return payload"""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

def hash_password(password: str) -> str:
    """Secure hash without bcrypt limit"""
    return pbkdf2_sha256.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password against hash"""
    return pbkdf2_sha256.verify(plain_password, hashed_password)

async def get_current_user(authorization: Optional[str] = Header(None)) -> Optional[dict]:
    """Extract user from Authorization header (optional)"""
    if not authorization:
        return None
    
    if not authorization.startswith("Bearer "):
        return None
    
    token = authorization.split(" ")[1]
    try:
        payload = verify_jwt_token(token)
        return payload
    except:
        return None

# ============= ROUTES =============

@app.get("/")
async def root():
    return HTMLResponse(
        """
        <h2>CaseMind Legal API</h2>
        <p><b>Authentication:</b></p>
        <ul>
            <li>POST /register - Create new account</li>
            <li>POST /login - Login to account</li>
        </ul>
        <p><b>Case Management:</b></p>
        <ul>
            <li>POST /generate_directive - Generate legal analysis (auth optional)</li>
            <li>POST /chat - Chat with case analysis (auth optional)</li>
            <li>GET /cases - Get all user cases (auth required)</li>
        </ul>
        """
    )

@app.post("/register")
async def register(request: Request):
    """Register new user account"""
    try:
        body = await request.json()
        email = body.get("email", "").strip().lower()
        password = body.get("password", "")
        
        if not email or not password:
            raise HTTPException(status_code=400, detail="Email and password are required")
        
        if len(password) < 6:
            raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
        
        # Truncate password to 72 bytes for bcrypt compatibility
        if len(password.encode('utf-8')) > 72:
            password = password.encode('utf-8')[:72].decode('utf-8', errors='ignore')
        
        # Check if user already exists
        existing_user = users_collection.find_one({"email": email})
        if existing_user:
            raise HTTPException(status_code=400, detail="Email already registered")
        
        # Create new user
        user_id = str(shortuuid.uuid())
        password_hash = hash_password(password)
        
        user_doc = {
            "_id": user_id,
            "email": email,
            "password_hash": password_hash,
            "created_at": datetime.utcnow().isoformat()
        }
        
        users_collection.insert_one(user_doc)
        
        # Generate JWT token
        token = create_jwt_token(user_id, email)
        
        return {
            "token": token,
            "userId": user_id,
            "email": email
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Registration error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/login")
async def login(request: Request):
    """Login to existing account"""
    try:
        body = await request.json()
        email = body.get("email", "").strip().lower()
        password = body.get("password", "")
        
        if not email or not password:
            raise HTTPException(status_code=400, detail="Email and password are required")
        
        # Truncate password to 72 bytes for bcrypt compatibility
        if len(password.encode('utf-8')) > 72:
            password = password.encode('utf-8')[:72].decode('utf-8', errors='ignore')
        
        # Find user
        user = users_collection.find_one({"email": email})
        if not user:
            raise HTTPException(status_code=401, detail="Invalid email or password")
        
        # Verify password
        if not verify_password(password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password")
        
        # Generate JWT token
        token = create_jwt_token(user["_id"], user["email"])
        
        return {
            "token": token,
            "userId": user["_id"],
            "email": user["email"]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Login error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/cases")
async def get_cases(current_user: dict = Depends(get_current_user)):
    """Get all cases for authenticated user"""
    if not current_user:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    user_id = current_user["user_id"]
    
    try:
        # Fetch user's conversations from MongoDB
        cases = list(
            conversations_collection
            .find({"user_id": user_id})
            .sort("created_at", -1)
        )
        
        # Format cases for response
        formatted_cases = []
        for case in cases:
            formatted_cases.append({
                "id": case["_id"],
                "case_facts": case.get("case_facts", ""),
                "created_at": case.get("created_at", datetime.utcnow().isoformat()),
                "summary": case.get("summary", "")
            })
        
        return {"cases": formatted_cases}
        
    except Exception as e:
        print(f"Error fetching cases: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/generate_directive")
async def generate_directive(
    request: Request,
    case_file: Optional[UploadFile] = File(None),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    current_user: Optional[dict] = Depends(get_current_user)
):
    """Generate legal directive with streaming response"""
    
    form_data = await request.form()
    case_description = form_data.get("case_description", "").strip()
    first_instruction = form_data.get("first_instruction", "").strip()
    
    # Extract text from file if provided
    raw_file_content = ""
    if case_file:
        file_bytes = await case_file.read()
        
        if case_file.content_type == 'application/pdf':
            try:
                pdf_file = BytesIO(file_bytes)
                reader = PdfReader(pdf_file)
                for page in reader.pages:
                    raw_file_content += page.extract_text() + "\n"
                
                if not raw_file_content.strip():
                    raise Exception("PDF contains no readable text")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"PDF extraction failed: {e}")
        
        elif case_file.content_type in ['text/plain', 'application/json', 'text/csv']:
            try:
                raw_file_content = file_bytes.decode("utf-8")
            except:
                raise HTTPException(status_code=400, detail="Failed to decode text file")
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
    
    # Combine file content and description
    case_facts = (raw_file_content + "\n\n" + case_description).strip()
    if not case_facts:
        raise HTTPException(status_code=400, detail="No case information provided")
    
    # Summarize if too long
    if len(case_facts) > 5000:
        try:
            case_facts = lawyer_summarize_case_facts(case_facts)
        except Exception as e:
            print(f"Summarization failed: {e}, using truncated text")
            case_facts = case_facts[:5000]
    
    # Generate conversation ID
    conversation_id = str(shortuuid.uuid())
    
    # Prepare session data
    user_id = current_user["user_id"] if current_user else None
    
    session_data = {
        "_id": conversation_id,
        "user_id": user_id,
        "case_facts": case_facts,
        "first_instruction": first_instruction,
        "created_at": datetime.utcnow().isoformat(),
        "history": [],
        "summary": case_description[:200] if case_description else case_facts[:200]
    }
    
    SESSION_STORE[conversation_id] = session_data
    
    # Save to MongoDB in background
    background_tasks.add_task(save_conversation_to_mongo, session_data)
    
    # Stream the analysis
    async def event_stream():
        try:
            # Send conversation ID first
            yield f"data: [ID: {conversation_id}]\n\n"
            
            # Stream the directive generation
            async for chunk in stream_reflexion_graph(case_facts):
                yield f"data: {chunk}\n\n"
                await asyncio.sleep(0)
            
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            error_msg = str(e)
            print(f"Streaming error: {error_msg}")
            
            # Handle Tavily rate limit errors specifically
            if "Error 432" in error_msg or "usage limit" in error_msg.lower():
                yield f'data: [ERROR] Tavily API usage limit exceeded. Please upgrade your Tavily plan at https://tavily.com or contact support@tavily.com\n\n'
            elif "tavily" in error_msg.lower():
                yield f'data: [ERROR] Search API error: {error_msg}. Please check your TAVILY_API_KEY configuration.\n\n'
            else:
                yield f"data: [ERROR] {error_msg}\n\n"
    
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.post("/chat")
async def chat(
    request: Request,
    background_tasks: BackgroundTasks,
    current_user: Optional[dict] = Depends(get_current_user)
):
    """Chat with existing case analysis"""
    try:
        body = await request.json()
        query = body.get("query", "").strip()
        conversation_id = body.get("conversation_id", "").strip()
        
        if not query or not conversation_id:
            raise HTTPException(status_code=400, detail="Query and conversation_id required")
        
        # Stream the chat response
        async def event_stream():
            try:
                async for chunk in stream_chat_response(
                    query, 
                    conversation_id, 
                    SESSION_STORE,
                    background_tasks
                ):
                    yield f"data: {chunk}\n\n"
                    await asyncio.sleep(0)
                
                yield "data: [DONE]\n\n"
                
            except Exception as e:
                print(f"Chat streaming error: {e}")
                yield f"data: [ERROR] {str(e)}\n\n"
        
        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

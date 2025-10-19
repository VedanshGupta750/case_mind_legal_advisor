from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import shortuuid
from io import BytesIO # NEW: Needed to handle file bytes
from pypdf import PdfReader # NEW: Needed for PDF text extraction

from chat_logic import stream_chat_response
from reflexion_graph_stream import stream_reflexion_graph
from mongo_client import save_conversation_to_mongo
from chains import lawyer_summarize_case_facts

SESSION_STORE = {}

app = FastAPI(title="Legal Advisor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return HTMLResponse(
        """
        <h3>Legal Advisor API</h3>
        <p><b>1. Generate Directive:</b> POST to <code>/generate_directive</code> with form data <code>case_file</code> (file upload) to start.</p>
        <p><b>2. Chat:</b> POST to <code>/chat</code> with JSON <code>{"query":"...", "conversation_id": "..."}</code> to have a conversation.</p>
        """
    )

@app.post("/generate_directive")
async def generate_directive(
    case_file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    
    # 1. Read the uploaded file content into memory
    file_bytes = await case_file.read()
    
    # 2. Determine file type and extract text
    if case_file.content_type == 'application/pdf':
        try:
            # Use BytesIO to wrap bytes into a file-like object for pypdf
            pdf_file = BytesIO(file_bytes)
            reader = PdfReader(pdf_file)
            
            # Extract text page by page
            raw_file_content = ""
            for page in reader.pages:
                raw_file_content += page.extract_text() + "\n"
                
            if not raw_file_content.strip():
                raise Exception("PDF contains no readable text (may require OCR).")

        except Exception as e:
            # Catch PDF specific errors or empty text errors
            raise HTTPException(status_code=400, detail=f"❌ PDF Text Extraction Failed: {e}")

    elif case_file.content_type in ['text/plain', 'application/json', 'text/csv'] or case_file.filename.endswith(('.txt', '.json')):
        # For standard text files, decode directly
        try:
            raw_file_content = file_bytes.decode("utf-8")
        except Exception:
            # Attempt to decode with a common alternative encoding if UTF-8 fails
            try:
                 raw_file_content = file_bytes.decode("latin-1")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"❌ Could not decode text file: {e}")

    else:
        # Reject unsupported file types for safety
        raise HTTPException(status_code=400, detail=f"❌ Unsupported file type: {case_file.content_type}. Please use PDF, TXT, or JSON.")


    new_conversation_id = shortuuid.uuid()
    
    SESSION_STORE[new_conversation_id] = {
        "id": new_conversation_id, 
        "case_facts": "[PENDING SUMMARIZATION]",
        "history": [],
        "full_directive": "" 
    }

    async def directive_and_save_generator():
        yield f"data: [CONVERSATION_ID] {new_conversation_id}\n\n"
        
        # 3. Lawyer Summarization Step (Now receives the extracted text string)
        yield "data: [INFO] 📄 Starting lawyer-style case summarization from file...\n\n"
        
        case_facts = await lawyer_summarize_case_facts(raw_file_content)

        # Update the session store with the summarized facts
        SESSION_STORE[new_conversation_id]["case_facts"] = case_facts

        yield "data: [INFO] ✅ Summarization complete. Starting directive generation.\n\n"
        yield f"data: [SUMMARIZED_FACTS_BEGIN] {case_facts}\n\n"

        # 4. Directive Generation Step (Uses the summarized facts)
        full_directive_parts = []
        async for chunk in stream_reflexion_graph(case_facts):
            full_directive_parts.append(chunk)
            yield f"data: {chunk}\n\n"
            await asyncio.sleep(0.001)

        full_directive = "".join(full_directive_parts)
        SESSION_STORE[new_conversation_id]["full_directive"] = full_directive
        
        background_tasks.add_task(
            save_conversation_to_mongo, SESSION_STORE[new_conversation_id]
        )
        
        yield f"data: [INFO] Directive generation complete. Syncing to DB in background.\n\n"

    return StreamingResponse(directive_and_save_generator(), media_type="text/event-stream")


@app.post("/chat")
async def chat(request: Request, background_tasks: BackgroundTasks):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    query = body.get("query")
    conversation_id = body.get("conversation_id")
    if not all([query, conversation_id]):
        raise HTTPException(status_code=400, detail="Missing 'query' or 'conversation_id'")

    async def sse_event_wrapper(generator):
        async for chunk in generator:
            yield f"data: {chunk}\n\n"
            await asyncio.sleep(0.001)

    return StreamingResponse(
        sse_event_wrapper(stream_chat_response(query, conversation_id, SESSION_STORE, background_tasks)),
        media_type="text/event-stream"
    )
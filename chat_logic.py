import os
import asyncio
import re
from typing import AsyncGenerator
from fastapi import BackgroundTasks
from google import genai
from google.genai import types
from mongo_client import get_conversation_from_mongo, save_conversation_to_mongo

# ======================================================
# ✅ 1. GOOGLE API SETUP (New SDK)
# ======================================================
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")
# Allow user to set model via env, default to 2.0 Flash for best tool support
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash") 

if not GOOGLE_API_KEY:
    raise ValueError("❌ Google API key not found. Please set GOOGLE_API_KEY in .env")

# Initialize the new Client
client = genai.Client(api_key=GOOGLE_API_KEY)

# ======================================================
# 🧠 2. SYSTEM PROMPT
# ======================================================
CHAT_SYSTEM_PROMPT = """
You are the AI Legal Strategos.
You have already generated a comprehensive “War Game Directive” for the user.  
Your current task is to answer follow-up questions based on the case context.

-------------------------
FORMATTING RULES
-------------------------
1. **PARAGRAPHS:** Separate paragraphs with TWO newlines.
2. **LISTS:** Use standard Markdown lists (- or 1.).
3. **HEADINGS:** Use ### for headings.
4. **SPACING:** Do not compress text.

-------------------------
CORE DIRECTIVES  
-------------------------
• Prioritize the War Game Directive for strategy.
• Use Google Search grounding for recent legal updates (include citations).
• Maintain your persona: clinical, precise, brutally honest.
• Structure every answer with clear sections.
"""

def build_chat_prompt(query: str, context: str) -> str:
    context = context[-12000:]
    return f"{CHAT_SYSTEM_PROMPT}\n\n[FULL CONTEXT]\n{context}\n\n[QUERY]\n{query}"

# ======================================================
# 🌊 3. STREAM CHAT RESPONSE
# ======================================================
async def stream_chat_response(
    query: str,
    conversation_id: str,
    session_store: dict,
    background_tasks: BackgroundTasks
) -> AsyncGenerator[str, None]:
    
    # 1. Retrieve Data
    context_data = session_store.get(conversation_id)
    if not context_data:
        context_data = get_conversation_from_mongo(conversation_id)
        if context_data:
            session_store[conversation_id] = context_data
        else:
            yield f"[ERROR] Conversation ID '{conversation_id}' not found.\\n"
            return

    # 2. Build Context
    primary_context = context_data.get("full_directive") or context_data.get("case_facts", "")
    history = context_data.get("history", [])
    history_str = "\nHistory:\n" + "\n".join(f"- {h}" for h in history[-10:])
    prompt = build_chat_prompt(query, primary_context + history_str)
    
    response_text = ""

    # 3. Generate Content (New SDK Syntax)
    try:
        # Define Tool (Correct syntax for Gemini 2.0 Flash)
        grounding_tool = types.Tool(
            google_search=types.GoogleSearch()
        )
        
        generate_config = types.GenerateContentConfig(
            tools=[grounding_tool],
            temperature=0.3
        )

        # Generate (Blocking call for stability with grounding)
        # ✅ FIX: Removed hardcoded "gemini-1.5-flash"
        response = client.models.generate_content(
            model=GOOGLE_MODEL, 
            contents=prompt,
            config=generate_config
        )
        
        if response.text:
            response_text = response.text.strip()
        
        # 4. Extract Grounding Metadata & Citations
        if response.candidates and response.candidates[0].grounding_metadata:
            metadata = response.candidates[0].grounding_metadata
            
            # Append Sources List
            if metadata.grounding_chunks:
                sources = []
                for chunk in metadata.grounding_chunks:
                    if chunk.web:
                        sources.append(f"- {chunk.web.title}: {chunk.web.uri}")
                
                if sources:
                    response_text += "\n\n**Sources (via Google Search):**\n" + "\n".join(sources)

    except Exception as e:
        print(f"❌ Tool Error: {e}. Retrying without tools...")
        try:
            # Fallback: Try without tools
            # ✅ FIX: Removed hardcoded "gemini-1.5-flash" here too
            response = client.models.generate_content(
                model=GOOGLE_MODEL,
                contents=prompt
            )
            response_text = response.text.strip() if response.text else ""
            response_text += "\n\n*(Note: Search unavailable, answer based on internal knowledge)*"
        except Exception as final_error:
            yield f"[ERROR] AI Generation Failed: {str(final_error)}\\n"
            return

    # 5. Save History
    context_data.setdefault("history", []).extend([f"User: {query}", f"AI: {response_text}"])
    background_tasks.add_task(save_conversation_to_mongo, context_data)

    # 6. Stream with Newline Escaping
    tokens = re.split(r'(\s+)', response_text)
    
    for token in tokens:
        safe_token = token.replace("\n", "\\n")
        yield safe_token
        await asyncio.sleep(0.01)

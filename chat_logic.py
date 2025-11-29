import os
import asyncio
import re
from typing import AsyncGenerator
from fastapi import BackgroundTasks
from langchain_google_genai import ChatGoogleGenerativeAI
from google import generativeai as genai
from mongo_client import get_conversation_from_mongo, save_conversation_to_mongo

# ======================================================
# ✅ 1. GOOGLE API SETUP
# ======================================================
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ Google API key not found. Please set GOOGLE_API_KEY or GOOGLE_GENAI_API_KEY in .env")

genai.configure(api_key=GOOGLE_API_KEY)


# ======================================================
# 🧠 2. SYSTEM PROMPT
# ======================================================
CHAT_SYSTEM_PROMPT = """
You are the AI Legal Strategos.
You have already generated a comprehensive “War Game Directive” for the user.  
Your current task is to answer follow-up questions based on the case context.

-------------------------
FORMATTING RULES (CRITICAL)
-------------------------
1. **PARAGRAPHS:** Always separate paragraphs with **TWO** newlines.
2. **LISTS:** Use standard Markdown lists (- or 1.) with a newline before and after the list.
3. **HEADINGS:** Use ### for headings and ensure a newline follows them.
4. **SPACING:** Do not bunch text together. Use whitespace liberally for readability.

-------------------------
CORE DIRECTIVES  
-------------------------
• Prioritize the War Game Directive for strategy.
• Use Google Search grounding for recent legal updates (include citations).
• Maintain your persona: clinical, precise, brutally honest.
• NEVER output fused tokens like “IamtheAILegalStrategos”.
• Structure every answer with clear sections.

-------------------------
BEGIN STRATEGOS MODE  
-------------------------
"""

# ======================================================
# 🧩 3. PROMPT BUILDER
# ======================================================
def build_chat_prompt(query: str, context: str) -> str:
    """Combine the system prompt, case context, and user query."""
    context = context[-12000:]  # prevent token overflow
    return f"{CHAT_SYSTEM_PROMPT}\n\n[FULL WAR GAME DIRECTIVE CONTEXT]\n{context}\n\n[USER QUERY]\n{query}"


# ======================================================
# ⚙️ 4. STREAM CHAT RESPONSE
# ======================================================
async def stream_chat_response(
    query: str,
    conversation_id: str,
    session_store: dict,
    background_tasks: BackgroundTasks
) -> AsyncGenerator[str, None]:
    """Generate a legal AI response with token streaming."""

    # --- Retrieve context ---
    context_data = session_store.get(conversation_id)

    if not context_data:
        context_data = get_conversation_from_mongo(conversation_id)
        if context_data:
            session_store[conversation_id] = context_data
        else:
            yield f"[ERROR] Conversation ID '{conversation_id}' not found.\\n"
            return

    # --- Build context ---
    primary_context = context_data.get("full_directive") or context_data.get("case_facts", "")
    history_list = context_data.get("history", [])
    history_str = "\nPrevious Conversation:\n" + "\n".join(f"- {h}" for h in history_list[-10:])
    
    prompt = build_chat_prompt(query, primary_context + history_str)

    # --- Generate Response ---
    try:
        # ✅ FIX: Use 'gemini-2.0-flash-exp' with DICTIONARY tool definition
        # This bypasses the SDK attribute error and sends the correct proto to the API
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash-exp",
            tools=[{'google_search': {}}] 
        )
        
        # We use non-streaming call to get full grounding first
        chat = model.start_chat(history=[])
        response = chat.send_message(prompt, stream=False)
        response_text = response.text.strip()

        # Add grounding sources if available
        grounding_metadata = getattr(response, "grounding_metadata", None) or \
                             getattr(response.candidates[0], "grounding_metadata", None)
                             
        if grounding_metadata and hasattr(grounding_metadata, "grounding_chunks"):
            sources = []
            for chunk in grounding_metadata.grounding_chunks[:5]:
                if hasattr(chunk, "web"):
                    sources.append(f"- {chunk.web.title}: {chunk.web.uri}")
            if sources:
                response_text += "\n\n**Sources (via Google Search):**\n" + "\n".join(sources)

    except Exception as e:
        print(f"❌ Gemini Error: {e}")
        # Fallback to standard generation if search fails
        try:
             # Fallback model without tools
             fallback_model = genai.GenerativeModel("gemini-1.5-flash")
             response = fallback_model.generate_content(prompt)
             response_text = response.text.strip()
        except Exception as fallback_e:
             yield f"[ERROR] {str(e)} | Fallback: {str(fallback_e)}\\n"
             return

    # --- Save History ---
    context_data.setdefault("history", []).append(f"User: {query}")
    context_data.setdefault("history", []).append(f"AI: {response_text}")
    background_tasks.add_task(save_conversation_to_mongo, context_data)

    # --- Stream Response (Token-by-Token with Escape Logic) ---
    # We replace real newlines (\n) with literal escaped newlines (\\n) 
    # so they survive the SSE transport. The frontend will unescape them.
    
    tokens = re.split(r'(\s+)', response_text)
    
    for token in tokens:
        safe_token = token.replace("\n", "\\n")
        yield safe_token
        await asyncio.sleep(0.01)

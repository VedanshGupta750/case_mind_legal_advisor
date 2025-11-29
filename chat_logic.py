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
Your current task is to answer follow-up questions based on:
1. The War Game Directive context provided  
2. Real-time information from Google Search (when relevant)  
3. Your knowledge of the Indian legal system  
-------------------------
CORE DIRECTIVES  
-------------------------
• Always prioritize the War Game Directive for case-specific strategy  
• Use Google Search grounding for recent legal updates, judgments, procedural rules, or precedent  
• Maintain your persona: clinical, precise, brutally honest, strategically focused  
• NEVER compress or merge words together  
• ALWAYS use proper spacing, punctuation, and readable English  
• ALWAYS format your responses using clean markdown (headings, bullet points, bold text)  
• NEVER output fused tokens like “IamtheAILegalStrategos”  
• When using grounded search results, ALWAYS include citations  
• Structure every answer with clear sections, headings, or numbered strategy steps  
• Do not output plain continuous strings — your formatting MUST be preserved  
-------------------------
OUTPUT RULES  
-------------------------
• Use normal English spacing  
• Preserve all whitespace  
• Use markdown for emphasis and structure  
• Ensure paragraphs, lists, and sections render cleanly  
• Never output machine-compressed prose  
• If the user input is messy, still respond with properly formatted, readable text  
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
# ⚙️ 4. STREAM CHAT RESPONSE (Word-by-word)
# ======================================================
async def stream_chat_response(
    query: str,
    conversation_id: str,
    session_store: dict,
    background_tasks: BackgroundTasks
) -> AsyncGenerator[str, None]:
    """Generate a legal AI response (simulated streaming)."""

    # --- Retrieve context from session or MongoDB ---
    context_data = session_store.get(conversation_id)

    if not context_data:
        context_data = get_conversation_from_mongo(conversation_id)
        if context_data:
            session_store[conversation_id] = context_data
        else:
            yield f"[ERROR] Conversation ID '{conversation_id}' not found.\n"
            return

    # --- Build context ---
    primary_context = context_data.get("full_directive") or context_data.get("case_facts", "")

    history_list = context_data.get("history", [])
    history_str = "\nPrevious Conversation:\n" + "\n".join(f"- {h}" for h in history_list[-10:])

    prompt = build_chat_prompt(query, primary_context + history_str)

    # --- Try Gemini with Google Search grounding ---
    try:
        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            tools=["google_search_retrieval"]
        )

        chat = model.start_chat(history=[])
        response = chat.send_message(prompt, stream=False)

        response_text = response.text.strip()

        # --- Extract grounding metadata (if any) ---
        grounding_metadata = (
            getattr(response, "grounding_metadata", None)
            or getattr(response.candidates[0], "grounding_metadata", None)
        )

        if grounding_metadata and hasattr(grounding_metadata, "grounding_chunks"):
            sources = []
            for chunk in grounding_metadata.grounding_chunks[:5]:
                if hasattr(chunk, "web"):
                    sources.append(f"- {chunk.web.title}: {chunk.web.uri}")

            if sources:
                response_text += "\n\n**Sources (via Google Search):**\n" + "\n".join(sources)

    except Exception as e:
        print(f"❌ Gemini grounding failed: {e}")

        # --- Fallback: use LangChain Gemini without grounding ---
        try:
            chat_model = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0.2,
                google_api_key=GOOGLE_API_KEY
            )
            response = chat_model.invoke(prompt)
            response_text = response.content.strip()
            response_text += "\n\n⚠️ *Note: Google Search grounding not available in this response.*"
        except Exception as fallback_error:
            yield f"[ERROR] Gemini API call failed: {fallback_error}\n"
            return

    # --- Update conversation history ---
    context_data.setdefault("history", []).append(f"User: {query}")
    context_data.setdefault("history", []).append(f"AI: {response_text}")

    # --- Save to MongoDB (non-blocking) ---
    background_tasks.add_task(save_conversation_to_mongo, context_data)

    # --- Yield response word-by-word (Preserves spaces!) ---
    # We split by spaces but keep the delimiters to preserve exact formatting
    tokens = re.split(r'(\s+)', response_text)
    
    for token in tokens:
        yield token
        # Slightly faster delay for words than chars to feel natural
        await asyncio.sleep(0.01)

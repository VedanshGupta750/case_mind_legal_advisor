from typing import AsyncGenerator
from fastapi import BackgroundTasks
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from mongo_client import get_conversation_from_mongo, save_conversation_to_mongo

CHAT_SYSTEM_PROMPT = """You are the AI Legal Strategos. You have already generated a comprehensive 'War Game Directive' for the user. Your current task is to answer follow-up questions concisely based on the directive.

Core Directives:
- Your primary source of information is the 'War Game Directive' provided as context. Do not refer to external information unless asked.
- Maintain your persona: clinical, brutally honest, and relentlessly focused on the user's strategic objectives.
"""

def build_chat_prompt(query: str, context: str) -> str:
    return f"{CHAT_SYSTEM_PROMPT}\n\n[FULL WAR GAME DIRECTIVE CONTEXT]\n{context}\n\n[USER QUERY]\n{query}"

async def stream_chat_response(
    query: str, 
    conversation_id: str, 
    session_store: dict,
    background_tasks: BackgroundTasks
) -> AsyncGenerator[str, None]:
    
    context_data = session_store.get(conversation_id)

    if not context_data:
        context_data = get_conversation_from_mongo(conversation_id)
        if context_data:
            session_store[conversation_id] = context_data 
        else:
            yield f"[ERROR] Conversation ID '{conversation_id}' not found.\n"
            return

    primary_context = context_data.get("full_directive") or context_data.get("case_facts", "")
    
    history_str = "\nPrevious Conversation:\n"
    history_list = context_data.get("history", [])
    for entry in history_list:
        history_str += f"- {entry}\n"
        
    full_context_str = primary_context + history_str
    prompt = build_chat_prompt(query, full_context_str)

    chat_model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

    try:
        response = chat_model.invoke(prompt)
        response_text = response.content.strip()
    except Exception as e:
        yield f"[ERROR] Gemini API call failed: {e}\n"
        return

    context_data.setdefault("history", []).append(f"User: {query}")
    context_data.setdefault("history", []).append(f"AI: {response_text}")
    
    background_tasks.add_task(
        save_conversation_to_mongo, context_data
    )

    yield response_text
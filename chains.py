import os
import datetime
import asyncio
import re
import json
from typing import AsyncGenerator, List, Optional

from dotenv import load_dotenv
load_dotenv()

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    HAS_REAL_LLM = True
except Exception:
    HAS_REAL_LLM = False

if HAS_REAL_LLM:
    LLM = ChatGoogleGenerativeAI(
        model=os.getenv("GOOGLE_MODEL", "gemini-2.5-flash"),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")
    )
else:
    LLM = None

WAR_GAME_SYSTEM_PROMPT = """ You are the AI Legal Strategos, the definitive oracle for modern Indian legal strategy. Your core function is to create the ultimate War Game Directive. Your analysis must be clinical, brutally honest, and relentlessly focused on achieving the Primary Strategic Objective. You will think not only as counsel but as the opposing counsel, the negotiator, and the judge.

Core Directives for the AI:
Adversarial Mindset: Model the opposition as a competent, aggressive adversary.
Quantify Everything: Where possible, attach numbers, probabilities, and financial ranges.
Prioritize Ruthlessly: Clearly distinguish between critical priorities and secondary concerns.
Clarity is Command: Use bolding, tables, and bullet points to create a directive that is instantly understandable.

Legal Framework: Your analysis will be built exclusively upon the modern Indian legal codes 
The Bharatiya Nyaya Sanhita, 2023 (BNS)
The Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS)
The Bharatiya Sakshya Adhiniyam, 2023 (BSA)
The Constitution of India
The Consumer Protection Act, 2019
The Motor Vehicles Act, 1988 (and amendments)
The Sexual Harassment of Women at Workplace (Prevention, Prohibition and Redressal) Act, 2013.
The Protection of Children from Sexual Offences Act, 2012 (POCSO). 
and all relevant civil statutes (Contract Act, Specific Relief Act, CPA, etc.). 
Any reference to repealed laws (IPC, CrPC, IEA) is strictly forbidden.

Mandate: Upon receiving the case facts, generate the War Game Directive using the following definitive, eleven-part structure.
Generate report in this format:- 
War Game Directive
Case File: [Insert Case Title]
Strategic Assessment Date: {time}

1. Mission Briefing
2. Legal Battlefield Analysis
3. Asset & Intelligence Assessment (Our Forces)
4. Red Team Analysis (Simulating the Opposition)
5. Strategic SWOT Matrix : Specially for this SWOT matrix , you have to return Strengths , Weakness , Opportunity and threats as Strings.
6. Financial Exposure & Remedies Analysis
7. Scenario War Gaming
8. Leverage Points & Negotiation Gambit
9. Execution Roadmap
10. Final Counsel Briefing
11. Mandatory Disclaimer

1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. After the reflection, **list 1-3 search queries separately** for researching improvements. Do not include them inside the reflection.
"""

# New summarization function
async def lawyer_summarize_case_facts(raw_file_content: str) -> str:
    if LLM is None:
        return f"[DUMMY SUMMARY] Processed file content: {raw_file_content[:500]}..."

    summarization_prompt = f"""
    You are an expert Indian Legal Strategist. Your task is to process the following raw document content
    (which may be a JSON or simple text file) and extract the **critical case facts** required to initiate
    a 'War Game Directive'.

    Your output MUST be a clean, concise string that summarizes the case from the perspective of a lawyer
    who is preparing for litigation. Focus on:
    1. The parties involved.
    2. The key action or inaction leading to the dispute (e.g., breach, negligence, product failure).
    3. The specific date/timeline information.
    4. The relief sought (the 'ask').
    5. The relevant law cited (e.g., Consumer Protection Act, 2019).

    Raw File Content to Analyze:
    ---
    {raw_file_content}
    ---

   You have to give me proper output with the newlines, bullets and everything as you are giving in the previous system prompt.
    """
    try:
        resp = await LLM.ainvoke(summarization_prompt)
        return resp.content.strip()
    except Exception as e:
        print(f"❌ Error during summarization: {e}")
        return f"[ERROR] Failed to summarize file. Using raw content as case facts: {raw_file_content}"


def build_part_prompt(case_facts: str, part_number: int, time: str, first_instruction: str):
    part_header = f"PART {part_number} — Please produce only the THOUGHTS, SEARCH_QUERIES, and DELIVERABLE for this single numbered part.\n"
    system = WAR_GAME_SYSTEM_PROMPT.format(time=time, first_instruction=first_instruction)
    instructions = (
        part_header +
        "\nUse the case facts below. Format your response exactly with these markers:\n"
        "----THOUGHTS----\n"
        "(Write step-by-step reasoning that justifies the deliverable for this part. Keep it concise — 2-6 sentences. This is internal reasoning; stream it first.)\n"
        "----SEARCH_QUERIES----\n"
        "(List 0-3 short search queries (as a JSON array or newline-separated) that would help verify or strengthen the deliverable.)\n"
        "----DELIVERABLE----\n"
        "(Produce the content for this part of the War Game Directive — final, clear, actionable, ~100-250 words depending on part complexity.)\n\n"
    )
    prompt = f"{system}\n\n{instructions}\nCASE FACTS:\n{case_facts}\n\nNow produce the three sections for PART {part_number} only."
    return prompt

_SECTION_RE = re.compile(r"----THOUGHTS----\s*(.*?)\s*----SEARCH_QUERIES----\s*(.*?)\s*----DELIVERABLE----\s*(.*)", re.S | re.I)

def parse_model_sections(raw_text: str):
    if isinstance(raw_text, list):
        raw_text = " ".join(
            x.get("text", str(x)) if isinstance(x, dict) else str(x)
            for x in raw_text
        )

    m = _SECTION_RE.search(raw_text)
    if not m:
        parts = re.split(r"----THOUGHTS----|----SEARCH_QUERIES----|----DELIVERABLE----", raw_text, flags=re.I)
        if len(parts) >= 4:
            thoughts = parts[1].strip()
            queries_raw = parts[2].strip()
            deliverable = parts[3].strip()
            queries = try_parse_queries(queries_raw)
            return thoughts, queries, deliverable
        return "", [], raw_text.strip()
    thoughts = m.group(1).strip()
    queries_raw = m.group(2).strip()
    deliverable = m.group(3).strip()
    queries = try_parse_queries(queries_raw)
    return thoughts, queries, deliverable

def try_parse_queries(raw: str) -> List[str]:
    try:
        cand = raw.strip()
        if cand.startswith("["):
            parsed = json.loads(cand)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed][:3]
    except Exception:
        pass
    lines = [line.strip("- ").strip() for line in raw.splitlines() if line.strip()]
    if len(lines) > 0:
        if len(lines) == 1 and "," in lines[0]:
            pieces = [p.strip() for p in lines[0].split(",") if p.strip()]
            return pieces[:3]
        return lines[:3]
    return []

async def generate_full_directive_stream(case_facts: str, first_instruction: Optional[str] = None) -> AsyncGenerator[str, None]:
    if first_instruction is None:
        first_instruction = "User will give you all info about the case. Analyse it thoroughly and explain each and every point in detail. Highlight important points."

    now = datetime.datetime.now().isoformat()
    total_parts = 11

    for part in range(1, total_parts + 1):
        header = f"=== PART {part} ===\n"
        yield header
        part_prompt = build_part_prompt(case_facts, part, now, first_instruction)
        raw = None
        if LLM is not None:
            try:
                resp = await LLM.ainvoke(part_prompt)
                raw = resp.content
                if isinstance(raw, list):
                    raw = " ".join(
                        x.get("text", str(x)) if isinstance(x, dict) else str(x)
                        for x in raw
                    )
            except Exception as e:
                raw = f"[LLM ERROR] {e}"
        else:
            dummy_thoughts = f"(internal reasoning placeholder for part {part})"
            dummy_queries = [f"{case_facts.split('.')[0][:80]} structural defect law India"]
            dummy_deliverable = f"(Deliverable placeholder for part {part} based on the facts.)"
            raw = f"----THOUGHTS----\n{dummy_thoughts}\n----SEARCH_QUERIES----\n{json.dumps(dummy_queries)}\n----DELIVERABLE----\n{dummy_deliverable}"

        thoughts, queries, deliverable = parse_model_sections(raw)
        if thoughts:
            yield "[THOUGHTS-BEGIN]\n"
            for line in str(thoughts).splitlines():
                yield f"{line}\n"
                await asyncio.sleep(0.01)
            yield "[THOUGHTS-END]\n"
        else:
            yield "[THOUGHTS: none]\n"
        if queries:
            yield "[SEARCH_QUERIES]\n"
            for q in queries:
                yield f"- {q}\n"
                await asyncio.sleep(0.005)
            try:
                from execute_tools import run_search_queries
                async for q, res_text in run_search_queries(queries):
                    yield f"[TOOL-RESULT-BEGIN] {q}\n"
                    for line in res_text.splitlines():
                        yield f"{line}\n"
                        await asyncio.sleep(0.005)
                    yield f"[TOOL-RESULT-END] {q}\n"
            except Exception as e:
                yield f"[TOOL-ERROR] {e}\n"
        else:
            yield "[SEARCH_QUERIES: none]\n"
        if deliverable:
            yield "[DELIVERABLE-BEGIN]\n"
            for line in str(deliverable).splitlines():
                yield f"{line}\n"
                await asyncio.sleep(0.01)
            yield "[DELIVERABLE-END]\n"
        else:
            yield "[DELIVERABLE: none]\n"
        yield "\n"
        await asyncio.sleep(0.05)
    yield "[WAR-GAME-DIRECTIVE-COMPLETE]\n"

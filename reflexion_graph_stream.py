from reflexion_graph_module import app as compiled_app
import asyncio

async def stream_reflexion_graph(case_facts: str):
    try:
        async for piece in compiled_app.stream_invoke(case_facts):
            yield piece
            await asyncio.sleep(0)
    except Exception as e:
        yield f"[ERROR] {e}\n"
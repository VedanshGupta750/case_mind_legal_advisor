from chains import generate_full_directive_stream

class ReflexionGraphApp:
    def __init__(self):
        pass

    def invoke(self, case_facts: str):
        import asyncio
        parts = []
        async def collect():
            async for piece in generate_full_directive_stream(case_facts):
                parts.append(piece)
        asyncio.run(collect())
        return "".join(parts)

    async def stream_invoke(self, case_facts: str):
        async for piece in generate_full_directive_stream(case_facts):
            yield piece

app = ReflexionGraphApp()
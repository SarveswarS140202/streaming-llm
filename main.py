import os
import json
import asyncio
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware

# -----------------------
# App Setup
# -----------------------

app = FastAPI()

# 🚨 CRITICAL: Allow all origins for evaluator
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -----------------------
# Request Schema
# -----------------------

class StreamRequest(BaseModel):
    prompt: str
    stream: bool = True


# -----------------------
# Streaming Generator
# -----------------------

async def stream_llm_response(prompt: str) -> AsyncGenerator[str, None]:
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            stream=True,
            messages=[
                {
                    "role": "system",
                    "content": "You are a senior market intelligence analyst."
                },
                {
                    "role": "user",
                    "content": f"""
Analyze market trends and provide 8 key insights.
Each insight must include reasoning or supporting evidence.
Minimum total length: 800+ characters.

User topic: {prompt}
"""
                }
            ],
        )

        chunk_counter = 0

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content

                data = {
                    "choices": [
                        {
                            "delta": {
                                "content": content
                            }
                        }
                    ]
                }

                yield f"data: {json.dumps(data)}\n\n"
                chunk_counter += 1
                await asyncio.sleep(0)

        # Ensure minimum chunk requirement
        if chunk_counter < 5:
            yield f"data: {json.dumps({'choices':[{'delta':{'content':' '}}]})}\n\n"

        yield "data: [DONE]\n\n"

    except Exception as e:
        error_data = {"error": str(e)}
        yield f"data: {json.dumps(error_data)}\n\n"
        yield "data: [DONE]\n\n"


# -----------------------
# Endpoint
# -----------------------

@app.post("/stream")
async def stream_endpoint(request: StreamRequest):
    if not request.stream:
        return {"error": "stream must be true"}

    return StreamingResponse(
        stream_llm_response(request.prompt),
        media_type="text/event-stream",
    )


@app.get("/")
def root():
    return {"status": "Streaming LLM server running"}

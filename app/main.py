import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from app.agent import support_agent

app = FastAPI(
    title="AI Customer Support & Incident Triage Agent",
    description="Stateful LangGraph support agent with RAG, tool calling, and human escalation.",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, examples=["Where is my order ORD-101?"])


class ChatResponse(BaseModel):
    reply: str
    category: str
    urgency: str
    latency_ms: float


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    start = time.perf_counter()
    try:
        out = support_agent.invoke({"messages": [HumanMessage(content=req.message)]})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return ChatResponse(
        reply=out["messages"][-1].content,
        category=out.get("category", "unknown"),
        urgency=out.get("urgency", "unknown"),
        latency_ms=latency_ms,
    )
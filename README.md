# AI Customer Support & Incident Triage Agent

A stateful, multi-step AI support agent built with **LangGraph**, **FastAPI**, **FAISS RAG**, and **Groq**. Instead of acting like a generic chatbot, it classifies incoming customer queries using structured outputs, enforces deterministic out-of-scope guardrails, retrieves grounded policy excerpts, checks live order data via tool calling, and automatically escalates critical incidents to human support.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Demo_UI-FF4B4B)

## Demo Video
> Replace this line with a 60-second screen recording or GIF showing `policy`, `order ORD-101`, `critical battery issue`, and `out-of-scope` queries in the Streamlit UI.

---

## Architecture Flow

```text
User Query (Streamlit UI / FastAPI POST /chat)
                    │
                    ▼
        [Classify Node (Pydantic)]
   Outputs: category | urgency | reason
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
   critical /   out-of-scope  order / policy
   high urgency  ("general")   (low/medium)
        │           │           │
        ▼           ▼           ▼
 [Escalate Node] [Refusal Node] [Agent Node (LLM + Tools)]
 Creates ticket  Fixed reply    ├── search_policies (FAISS RAG)
 TKT-XXXXXX      (0 extra LLM   ├── check_order_status (DB lookup)
                  calls)        └── create_support_ticket (fallback)
        │           │           │
        └───────────┴───────────┘
                    │
                    ▼
       JSON Response + Metadata
   { reply, category, urgency, latency_ms }

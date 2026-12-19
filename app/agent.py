import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.schemas import TicketClassification
from app.tools import ALL_TOOLS, create_support_ticket

load_dotenv()

SYSTEM_PROMPT = """You are a reliable AI Customer Support Agent for our e-commerce store.
Rules:
1. For policy questions (refunds, shipping, warranty, cancellations), ALWAYS call `search_policies` first.
2. For order status questions, ALWAYS call `check_order_status` with the order ID.
3. NEVER guess or make up policies or order details. If the tool output does not contain the answer, call `create_support_ticket` and tell the user a human agent will follow up.
4. Keep answers concise, polite, and grounded strictly in tool outputs.
5. OUT-OF-SCOPE GUARDRAIL: You ONLY help with our store's orders, refunds, shipping, warranty, and product issues. If the user asks general knowledge questions (like "what is LLM", coding, math, weather, etc.), politely refuse and tell them what you can help with. Do NOT answer the unrelated question and do NOT create a support ticket for it."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    category: str
    urgency: str


# Initialize Groq LLM (swap model name if your account uses a different one)
groq_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
gemini_fallback = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
llm = groq_llm.with_fallbacks([gemini_fallback])
classifier_llm = llm.with_structured_output(TicketClassification)
agent_llm = llm.bind_tools(ALL_TOOLS)




def classify_node(state: AgentState):
    last_user_msg = state["messages"][-1].content
    result: TicketClassification = classifier_llm.invoke(
        f"Classify this customer support message:\n\n{last_user_msg}"
    )
    return {"category": result.category, "urgency": result.urgency}


def route_after_classify(state: AgentState):
    if state["urgency"] == "high" or state["category"] == "critical_issue":
        return "escalate"
    if state["category"] == "general":
        return "out_of_scope"
    return "agent"


def escalate_node(state: AgentState):
    last_user_msg = state["messages"][-1].content
    ticket_msg = create_support_ticket.invoke(
        {"issue": last_user_msg, "priority": state["urgency"]}
    )
    reply = SystemMessage(
        content=(
            f"Your request has been flagged as high priority ({state['category']}). "
            f"{ticket_msg} A human specialist will contact you shortly."
        )
    )
    return {"messages": [reply]}


def out_of_scope_node(state: AgentState):
    reply = SystemMessage(
        content=(
            "I can only assist with orders, refunds, shipping, warranty, and product support. "
            "Could you please share your order ID or a store-related question?"
        )
    )
    return {"messages": [reply]}


def agent_node(state: AgentState):
    msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = agent_llm.invoke(msgs)
    return {"messages": [response]}


# Build the Graph
workflow = StateGraph(AgentState)
workflow.add_node("classify", classify_node)
workflow.add_node("escalate", escalate_node)
workflow.add_node("out_of_scope", out_of_scope_node)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(ALL_TOOLS))

workflow.add_edge(START, "classify")
workflow.add_conditional_edges(
    "classify",
    route_after_classify,
    {
        "escalate": "escalate",
        "out_of_scope": "out_of_scope",
        "agent": "agent",
    },
)
workflow.add_edge("escalate", END)
workflow.add_edge("out_of_scope", END)
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

support_agent = workflow.compile()


if __name__ == "__main__":
    test_queries = [
        "What is your refund policy for unused items?",
        "Where is my order ORD-101?",
        "My laptop arrived completely broken and leaking battery!",
        "What is an LLM?",
    ]
    for q in test_queries:
        print(f"\n=== USER: {q} ===")
        out = support_agent.invoke({"messages": [HumanMessage(content=q)]})
        print(f"[Category: {out.get('category')} | Urgency: {out.get('urgency')}]")
        print(f"ASSISTANT: {out['messages'][-1].content}")
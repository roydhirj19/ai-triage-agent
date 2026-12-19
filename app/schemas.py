from typing import Literal
from pydantic import BaseModel, Field


# class TicketClassification(BaseModel):
#     category: Literal["order_lookup", "policy_question", "critical_issue", "general"] = Field(
#         description="The main category of the customer's message."
#     )
#     urgency: Literal["low", "medium", "high"] = Field(
#         description="Urgency level. Mark 'high' for damaged items, fraud, payment failures, or angry complaints."
#     )
#     reason: str = Field(
#         description="One-sentence reason for this classification."
#     )

class TicketClassification(BaseModel):
    category: Literal["order_lookup", "policy_question", "critical_issue", "general"] = Field(
        description=(
            "Use 'policy_question' for ANY question about shipping times, delivery SLAs, refunds, "
            "returns, warranties, or cancellations. "
            "Use 'order_lookup' when checking a specific order ID (e.g., ORD-101). "
            "Use 'critical_issue' for damaged, broken, smoking, hacked, or double-charged issues. "
            "Use 'general' ONLY for off-topic/non-store questions (e.g., coding, trivia, weather, LLM)."
        )
    )
    urgency: Literal["low", "medium", "high"] = Field(
        description="Mark 'high' for damaged items, safety risks, fraud, payment failures, or angry complaints."
    )
    reason: str = Field(description="One-sentence reason for this classification.")
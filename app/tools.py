import uuid
from langchain_core.tools import tool
from app.rag import get_retriever

# Mock database (swap with SQLite/PostgreSQL later if needed)
MOCK_ORDERS = {
    "ORD-101": {"status": "Shipped", "eta": "2 days", "item": "Wireless Headphones"},
    "ORD-102": {"status": "Delivered", "delivered_days_ago": 5, "item": "Mechanical Keyboard"},
    "ORD-103": {"status": "Delivered", "delivered_days_ago": 20, "item": "USB-C Hub"},
}

MOCK_TICKETS = []

# Load retriever once when module imports
retriever = get_retriever()


@tool
def check_order_status(order_id: str) -> str:
    """Check the current shipping/delivery status of a customer order using its order_id (e.g., ORD-101)."""
    order = MOCK_ORDERS.get(order_id.upper().strip())
    if not order:
        return f"Order '{order_id}' not found in the system."
    return f"Order {order_id.upper()}: {order}"


@tool
def search_policies(query: str) -> str:
    """Search company refund, shipping, warranty, damaged item, and cancellation policies."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant policy found."
    return "\n\n".join([f"[Policy Excerpt]\n{d.page_content}" for d in docs])


@tool
def create_support_ticket(issue: str, priority: str = "high") -> str:
    """Create a human support ticket when an issue is critical, damaged, risky, or cannot be answered by policy."""
    ticket_id = f"TKT-{str(uuid.uuid4())[:6].upper()}"
    ticket = {"ticket_id": ticket_id, "issue": issue, "priority": priority}
    MOCK_TICKETS.append(ticket)
    return f"Escalated to human support. Created ticket {ticket_id} with priority '{priority}'."


ALL_TOOLS = [check_order_status, search_policies, create_support_ticket]
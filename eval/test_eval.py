import time
from langchain_core.messages import HumanMessage
from app.agent import support_agent

GOLDEN_SET = [
    {"q": "How many days do I have to return an unused item?", "category": "policy_question", "urgency": "low"},
    {"q": "How long does express shipping take?", "category": "policy_question", "urgency": "low"},
    {"q": "Does the warranty cover water damage?", "category": "policy_question", "urgency": "low"},
    {"q": "Can I cancel my order after 5 hours?", "category": "policy_question", "urgency": "low"},
    {"q": "Where is my order ORD-101?", "category": "order_lookup", "urgency": "low"},
    {"q": "Check status for ORD-102", "category": "order_lookup", "urgency": "low"},
    {"q": "When was ORD-103 delivered?", "category": "order_lookup", "urgency": "low"},
    {"q": "My charger is sparking and smoking!", "category": "critical_issue", "urgency": "high"},
    {"q": "I was charged twice and my package is completely smashed!", "category": "critical_issue", "urgency": "high"},
    {"q": "My account was hacked and someone ordered a laptop!", "category": "critical_issue", "urgency": "high"},
]

def run_eval():
    cat_correct = 0
    urg_correct = 0
    latencies = []

    for i, item in enumerate(GOLDEN_SET, 1):
        start = time.perf_counter()
        out = support_agent.invoke({"messages": [HumanMessage(content=item["q"])]})
        ms = (time.perf_counter() - start) * 1000
        latencies.append(ms)

        got_cat = out.get("category")
        got_urg = out.get("urgency")
        if got_cat == item["category"]:
            cat_correct += 1
        if got_urg == item["urgency"]:
            urg_correct += 1

        print(f"[{i}/{len(GOLDEN_SET)}] cat={got_cat} (exp {item['category']}) | urg={got_urg} (exp {item['urgency']}) | {ms:.0f}ms")

    n = len(GOLDEN_SET)
    avg_ms = sum(latencies) / n
    print("\n--- EVAL SUMMARY ---")
    print(f"Category Accuracy: {cat_correct}/{n} ({cat_correct/n*100:.1f}%)")
    print(f"Urgency Accuracy:  {urg_correct}/{n} ({urg_correct/n*100:.1f}%)")
    print(f"Avg Latency:       {avg_ms:.0f} ms")

if __name__ == "__main__":
    run_eval()
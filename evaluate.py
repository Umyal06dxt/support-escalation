import json
from collections import defaultdict

from graph.router_graph import run_support_graph

TICKETS_PATH = "data/tickets.json"


def load_tickets() -> list:
    with open(TICKETS_PATH, "r") as f:
        return json.load(f)


def evaluate(tickets: list) -> dict:
    total = 0
    correct = 0
    category_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    mismatches = []

    for ticket in tickets:
        result = run_support_graph(ticket["customer_message"])
        resolved_by = result["resolved_by"]
        expected = ticket["expected_tier"]
        category = ticket["category"]

        total += 1
        category_stats[category]["total"] += 1

        is_correct = resolved_by == expected
        if is_correct:
            correct += 1
            category_stats[category]["correct"] += 1
        else:
            mismatches.append(
                {
                    "id": ticket["id"],
                    "category": category,
                    "customer_message": ticket["customer_message"],
                    "expected_tier": expected,
                    "resolved_by": resolved_by,
                    "confidence_score": result["confidence_score"],
                    "confidence_reason": result["confidence_reason"],
                }
            )

        status = "OK" if is_correct else "MISMATCH"
        print(f"[{ticket['id']}] expected={expected} actual={resolved_by} {status}")

    return {
        "total": total,
        "correct": correct,
        "category_stats": category_stats,
        "mismatches": mismatches,
    }


def print_summary(results: dict) -> None:
    total = results["total"]
    correct = results["correct"]
    category_stats = results["category_stats"]
    mismatches = results["mismatches"]

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    accuracy = (correct / total * 100) if total else 0.0
    print(f"\nOverall accuracy: {correct}/{total} ({accuracy:.1f}%)")

    print("\nBreakdown by category:")
    for category in sorted(category_stats):
        stats = category_stats[category]
        cat_accuracy = (stats["correct"] / stats["total"] * 100) if stats["total"] else 0.0
        print(f"  {category:15s} {stats['correct']}/{stats['total']} ({cat_accuracy:.1f}%)")

    print(f"\nMismatched tickets ({len(mismatches)}):")
    if not mismatches:
        print("  None — every ticket routed as expected.")
    for m in mismatches:
        print(f"\n  [{m['id']}] category={m['category']}")
        print(f"    message: {m['customer_message']}")
        print(
            f"    expected: {m['expected_tier']}  actual: {m['resolved_by']}  "
            f"confidence: {m['confidence_score']}"
        )
        print(f"    reason: {m['confidence_reason']}")


if __name__ == "__main__":
    tickets = load_tickets()
    results = evaluate(tickets)
    print_summary(results)

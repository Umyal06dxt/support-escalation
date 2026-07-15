from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.tier_one import answer_as_tier_one
from agents.confidence import score_confidence, CONFIDENCE_THRESHOLD
from agents.tier_two import answer_as_tier_two
from logs.logger import log_resolution


class SupportState(TypedDict):
    customer_message: str
    already_escalated: bool
    tier_one_transcript: list
    tier_two_transcript: list
    tier_one_response: str
    tier_one_can_resolve: bool
    confidence_score: int
    confidence_reason: str
    escalation_reason: str
    tier_two_response: str
    resolved_by: str


def tier_one_node(state: SupportState) -> dict:
    result = answer_as_tier_one(state["tier_one_transcript"], state["customer_message"])
    return {
        "tier_one_response": result["response"],
        "tier_one_can_resolve": result["can_resolve"],
        "tier_one_transcript": result["transcript"],
    }


def confidence_node(state: SupportState) -> dict:
    result = score_confidence(
        state["customer_message"],
        state["tier_one_response"],
        state["tier_one_can_resolve"],
    )
    return {
        "confidence_score": result["confidence"],
        "confidence_reason": result["reason"],
        "resolved_by": "tier_one",
    }


def tier_two_node(state: SupportState) -> dict:
    if state["already_escalated"]:
        result = answer_as_tier_two(state["tier_two_transcript"], state["customer_message"])
        escalation_reason = state["escalation_reason"]
    else:
        result = answer_as_tier_two(
            [],
            state["customer_message"],
            tier_one_response=state["tier_one_response"],
            escalation_reason=state["confidence_reason"],
        )
        escalation_reason = state["confidence_reason"]

    return {
        "tier_two_response": result["response"],
        "tier_two_transcript": result["transcript"],
        "resolved_by": "tier_two",
        "escalation_reason": escalation_reason,
    }


def route_start(state: SupportState) -> str:
    return "tier_two" if state["already_escalated"] else "tier_one"


def route_after_confidence(state: SupportState) -> str:
    if not state["tier_one_can_resolve"]:
        return "escalate"
    if state["confidence_score"] >= CONFIDENCE_THRESHOLD:
        return "end"
    return "escalate"


workflow = StateGraph(SupportState)

workflow.add_node("tier_one_node", tier_one_node)
workflow.add_node("confidence_node", confidence_node)
workflow.add_node("tier_two_node", tier_two_node)

workflow.add_conditional_edges(
    START,
    route_start,
    {"tier_one": "tier_one_node", "tier_two": "tier_two_node"},
)
workflow.add_edge("tier_one_node", "confidence_node")
workflow.add_conditional_edges(
    "confidence_node",
    route_after_confidence,
    {"end": END, "escalate": "tier_two_node"},
)
workflow.add_edge("tier_two_node", END)

compiled_graph = workflow.compile()


def new_conversation() -> dict:
    """A fresh, empty conversation — pass this to run_support_turn() and keep
    reusing the same object across turns so context is preserved."""
    return {
        "tier_one_transcript": [],
        "tier_two_transcript": [],
        "escalated": False,
        "escalation_reason": "",
    }


def run_support_turn(conversation: dict, customer_message: str) -> dict:
    """Run one customer turn against an ongoing conversation, mutating
    `conversation` in place so the next call has full context."""
    initial_state: SupportState = {
        "customer_message": customer_message,
        "already_escalated": conversation["escalated"],
        "tier_one_transcript": conversation["tier_one_transcript"],
        "tier_two_transcript": conversation["tier_two_transcript"],
        "tier_one_response": "",
        "tier_one_can_resolve": True,
        "confidence_score": 0,
        "confidence_reason": "",
        "escalation_reason": conversation["escalation_reason"],
        "tier_two_response": "",
        "resolved_by": "",
    }
    final_state = compiled_graph.invoke(initial_state)

    conversation["tier_one_transcript"] = final_state["tier_one_transcript"]
    conversation["tier_two_transcript"] = final_state["tier_two_transcript"]
    if final_state["resolved_by"] == "tier_two":
        conversation["escalated"] = True
        conversation["escalation_reason"] = final_state["escalation_reason"]

    log_resolution(
        customer_message=customer_message,
        resolved_by=final_state["resolved_by"],
        confidence_score=final_state["confidence_score"],
    )

    return final_state


def run_support_graph(customer_message: str) -> dict:
    """Single-shot convenience wrapper for one-off queries with no prior
    context (e.g. evaluate.py, which treats each ticket independently)."""
    return run_support_turn(new_conversation(), customer_message)

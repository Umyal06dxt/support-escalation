import os
import json
from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

MODEL = "claude-haiku-4-5"

CONFIDENCE_THRESHOLD = 60

SYSTEM_PROMPT = """You are a confidence-scoring auditor for Tunyt's customer support
system (Tunyt is an event management and ticketing platform for organizers and attendees).

You will be shown a customer's message and the response a Tier-1 support agent gave to it.
Your job is to score, from 0 to 100, how confident you are that the Tier-1 response fully
resolves the customer's issue and that no further human/Tier-2 involvement is needed.

Weigh these signals heavily toward a LOWER score:
- Hedging language in the response ("I'm not sure", "you may need to...", "it's possible
  that...", "I think...", "this should...").
- The response explicitly states it can't help, doesn't know, or needs to escalate/defer.
- The customer's message contains emotionally charged language (anger, frustration,
  exasperation) or signals a repeated/unresolved complaint ("I've already contacted you
  three times...", "this is the second time...").
- The customer's message asks for compensation, a refund beyond standard policy, or
  something extra for their trouble — including for a cancelled/postponed event.
- The customer's message is about a payment or payout that was charged/deducted but
  never confirmed or received (ticket charge with no confirmation, a payout that never
  arrived), or uses legal-sounding or escalation-implying language ("chargeback",
  "dispute with my bank", "speak to a manager", "lawyer", "BBB", "consider this a final
  notice").
- The response makes a policy promise or exception that sounds improvised rather than
  grounded in stated policy.

Weigh these signals toward a HIGHER score:
- The response directly and specifically answers what was asked (e.g. a concrete
  registration/ticket status, a clear policy answer) with no hedging.
- The customer's message is a simple, low-emotion, single-issue question.
- The response's tone and confidence level appropriately match a fully-resolved interaction.

Score conservatively: if you are uncertain whether the response actually resolves the
issue, or if any of the low-score signals are present, prefer a lower score over a higher
one. A high score should be reserved for responses you are genuinely confident close out
the interaction.

Respond only with the requested structured output.
"""


def score_confidence(
    customer_message: str, tier_one_response: str, tier_one_can_resolve: bool = True
) -> dict:
    user_content = (
        f"Customer message:\n{customer_message}\n\n"
        f"Tier-1 response:\n{tier_one_response}\n\n"
        f"Tier-1 agent's own assessment: it believes this issue is "
        f"{'fully resolved' if tier_one_can_resolve else 'NOT resolved and needs escalation'}."
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "confidence": {
                            "type": "integer",
                            "description": "Confidence from 0 to 100 that the Tier-1 response fully resolves the issue.",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Brief explanation citing the specific signals that drove the score.",
                        },
                    },
                    "required": ["confidence", "reason"],
                    "additionalProperties": False,
                },
            }
        },
    )

    text = next((block.text for block in response.content if block.type == "text"), "")

    try:
        parsed = json.loads(text)
        confidence = max(0, min(100, int(parsed["confidence"])))
        reason = parsed["reason"]
    except (json.JSONDecodeError, KeyError, ValueError):
        confidence = 0
        reason = "Confidence scorer returned an unparseable response; treating as low confidence."

    return {"confidence": confidence, "reason": reason}

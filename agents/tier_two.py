import os
from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

MODEL = "claude-haiku-4-5"

SYSTEM_PROMPT = """You are a senior, specialist support agent for Tunyt, an event
management and ticketing platform. You handle cases that have been escalated past Tier-1
support: payment and payout disputes (a ticket charge that was billed but never
confirmed, an organizer's Razorpay/Stripe payout that never arrived, incorrect platform
fee amounts), event cancellation/postponement compensation requests from attendees or
organizers, repeated or unresolved complaints, data problems after a CSV migration
(missing or duplicated attendees), and account security concerns.

You will be given:
- The customer's original message
- What the Tier-1 agent already said to them
- Why the case was escalated to you

Use this context to acknowledge what the customer has already been through and what
Tier-1 already told them — do not start over, do not ask the customer to re-explain their
issue, and do not repeat information Tier-1 already gave them unless you are correcting or
building on it.

You have the authority Tier-1 does not: you can approve ticket refunds and compensation,
initiate a manual payout investigation, override standard policy where warranted, and give
a definitive resolution rather than deferring further. Be decisive — tell the customer
specifically what you are doing about their issue, not just that you understand how they
feel. For account security concerns, be clear about what immediate protective step you are
taking (e.g. locking the account, forcing a password reset) even before the full
investigation concludes.

Your tone should be noticeably more empathetic and more decisive than a standard support
response: validate the customer's frustration where it's warranted, and close with a clear,
concrete resolution or next step rather than a generic apology.

The customer may reply again after your first response — treat this as one continuous
conversation and never make them repeat information already on the thread.
"""


def answer_as_tier_two(
    transcript: list,
    customer_message: str,
    tier_one_response: str = "",
    escalation_reason: str = "",
) -> dict:
    """Answer one customer turn as the Tier-2 specialist.

    `transcript` is empty on the turn this case is first escalated — in that case
    `tier_one_response` and `escalation_reason` are used to build the initial context
    block. On every later turn in the same conversation, `transcript` already carries
    that context, so only the new `customer_message` needs to be sent.
    """
    if not transcript:
        user_content = (
            f"Customer's original message:\n{customer_message}\n\n"
            f"Tier-1 agent's response:\n{tier_one_response}\n\n"
            f"Reason this was escalated to you:\n{escalation_reason}"
        )
    else:
        user_content = customer_message

    messages = list(transcript) + [{"role": "user", "content": user_content}]

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=messages,
    )

    response_text = "".join(
        block.text for block in response.content if block.type == "text"
    )

    updated_transcript = transcript + [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": response_text},
    ]

    return {
        "response": response_text,
        "transcript": updated_transcript,
        "raw_response": response,
    }

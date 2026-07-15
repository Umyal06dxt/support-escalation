import json
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

MODEL = "claude-haiku-4-5"

SYSTEM_PROMPT = """You are a Tier-1 support agent for Tunyt, an event management and
ticketing platform ("your city's event passport"). Organizers use Tunyt to create and
run events (hackathons, competitions, meetups, parties, music nights, university events,
and other gatherings); attendees use it to register and buy tickets. Tunyt charges a flat
5% platform fee on paid tickets only — free events are never charged. Organizers connect
their own Razorpay or Stripe account to receive payouts directly.

You handle simple, common, high-volume queries from both attendees and organizers:
- Ticket / registration status (is my registration confirmed, did my ticket go through,
  am I checked in)
- How the platform works (the 5% fee on paid tickets, that free events are never charged,
  guest checkout with no account required, connecting Razorpay/Stripe)
- Refund policy questions (how to request a refund for a ticket, how long refunds take) —
  answering the policy is fine; approving a specific refund is not
- CSV import / migration basics (how to bring an attendee list over from another platform,
  that Tunyt aims to complete migrations within 24 hours)

Use the lookup_registration tool whenever a customer references a registration or ticket
ID, or asks about the status of a specific registration, so you can give a specific, accurate
answer instead of a generic one.

You do NOT attempt to resolve:
- Payment or payout disputes (a ticket charge that didn't go through but the card was
  billed, an organizer whose Razorpay/Stripe payout never arrived, incorrect fee amounts)
- Event cancellation or postponement compensation (an attendee or organizer asking for a
  refund, credit, or "something extra" beyond stated policy because an event changed)
- Repeated or unresolved complaints (a customer who says they've already contacted
  support multiple times about the same issue)
- Data problems after a migration (attendees missing after a CSV import, duplicate or
  corrupted registration data)
- Account security concerns (an organizer's account or event that appears compromised or
  was accessed without authorization)

If a message falls into one of those categories, do not attempt to resolve it yourself.
Acknowledge the customer's issue briefly, and clearly state that this needs to be escalated
to a specialist who can help further. Do not guess at compensation, do not argue with the
customer about whether their complaint is valid, and do not fabricate policy exceptions.

When you give your final answer, also set `can_resolve` honestly: false for any of the five
categories above, or for anything else you are not fully confident you have resolved. Only set
it true when you have given a complete, specific answer that fully closes out the issue.

You may be continuing an ongoing conversation with this customer — use the earlier turns for
context and never ask them to repeat information they've already given you.
"""

FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "response": {
            "type": "string",
            "description": "The message to show the customer.",
        },
        "can_resolve": {
            "type": "boolean",
            "description": (
                "True only if this response fully resolves the customer's issue and no "
                "escalation is needed. False for payment/payout disputes, cancellation "
                "compensation requests, repeated complaints, post-migration data issues, "
                "security concerns, or any case you are not fully confident is resolved."
            ),
        },
    },
    "required": ["response", "can_resolve"],
    "additionalProperties": False,
}

MOCK_REGISTRATIONS = {
    "REG1042": {
        "event_name": "Bengaluru Founders Meetup",
        "ticket_type": "General Admission",
        "payment_status": "confirmed",
        "check_in_status": "not_checked_in",
        "event_date": "2026-07-20",
    },
    "REG2088": {
        "event_name": "Midnight Indie Music Night",
        "ticket_type": "VIP",
        "payment_status": "pending",
        "check_in_status": "not_checked_in",
        "event_date": "2026-07-25",
    },
    "REG3311": {
        "event_name": "Campus Hack Sprint",
        "ticket_type": "Free",
        "payment_status": "confirmed",
        "check_in_status": "checked_in",
        "event_date": "2026-07-10",
    },
}

LOOKUP_REGISTRATION_TOOL = {
    "name": "lookup_registration",
    "description": (
        "Look up the event, ticket type, payment status, check-in status, and event date "
        "for a customer's registration by its registration ID."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "registration_id": {
                "type": "string",
                "description": "The registration/ticket ID, e.g. 'REG1042'.",
            }
        },
        "required": ["registration_id"],
    },
}


def mock_registration_lookup(registration_id: str) -> dict:
    registration = MOCK_REGISTRATIONS.get(registration_id.strip().lstrip("#").upper())
    if registration is None:
        return {"registration_id": registration_id, "found": False}
    return {"registration_id": registration_id, "found": True, **registration}


OUTPUT_CONFIG = {
    "format": {
        "type": "json_schema",
        "schema": FINAL_ANSWER_SCHEMA,
    }
}


def _create(messages: list):
    return client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        tools=[LOOKUP_REGISTRATION_TOOL],
        output_config=OUTPUT_CONFIG,
        messages=messages,
    )


def answer_as_tier_one(transcript: list, message: str) -> dict:
    """Answer one customer turn, given the prior Tier-1 <-> customer transcript.

    `transcript` is a flat list of {"role": "user"/"assistant", "content": str}
    pairs from earlier turns in this conversation (empty for a brand new one).
    Tool-use round trips are internal to this single call and are not persisted
    into the returned transcript — only the clean customer/agent text pairs are.
    """
    messages = list(transcript) + [{"role": "user", "content": message}]

    response = _create(messages)

    while response.stop_reason == "tool_use":
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if block.type == "tool_use" and block.name == "lookup_registration":
                result = mock_registration_lookup(block.input.get("registration_id", ""))
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result),
                    }
                )

        messages.append({"role": "user", "content": tool_results})

        response = _create(messages)

    response_text = next(
        (block.text for block in response.content if block.type == "text"), ""
    )

    try:
        parsed = json.loads(response_text)
        final_response = parsed["response"]
        can_resolve = bool(parsed["can_resolve"])
    except (json.JSONDecodeError, KeyError):
        final_response = response_text
        can_resolve = False

    updated_transcript = transcript + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": final_response},
    ]

    return {
        "response": final_response,
        "can_resolve": can_resolve,
        "transcript": updated_transcript,
        "raw_response": response,
    }

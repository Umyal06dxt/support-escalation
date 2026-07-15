# Support Escalation

An AI customer support triage system for **Tunyt**, an event management and
ticketing platform ("your city's event passport") — organizers create and run
events, attendees register and buy tickets, and Tunyt takes a flat 5% platform
fee on paid tickets (free events are never charged). Built entirely on
**Claude Haiku 4.5**.

This is a real, multi-turn conversation, not a one-shot classifier: every
customer message is first handled by a Tier-1 agent; an independent
confidence scorer then judges whether that response actually resolves the
issue, and anything that Tier-1 itself flags as unresolved (or that scores
below threshold) is automatically escalated to a more senior Tier-2 agent
with full context of what was already tried. Once a conversation escalates,
every subsequent message in that thread goes straight to Tier-2 — the
customer stays with the specialist and is never bounced back to Tier-1 or
asked to repeat themselves.

## Layered architecture

The system is split into four layers, each with a single responsibility:

| Layer | File(s) | Responsibility |
| --- | --- | --- |
| **Presentation** | `app.py` | Streamlit chat UI — renders the running thread, collects the next customer message, shows dashboard stats. Knows nothing about prompts or models. |
| **Orchestration** | `graph/router_graph.py` | The LangGraph state machine — wires Tier-1 → confidence check → (optionally) Tier-2 per turn, decides the routing edge (including whether to skip straight to an already-escalated Tier-2), threads conversation transcripts across turns, and triggers logging. Knows nothing about UI or prompt wording. |
| **Agents** | `agents/tier_one.py`, `agents/confidence.py`, `agents/tier_two.py` | Each agent is a pure function of its inputs (a transcript + the new message) — a single Anthropic API call (with tool use for Tier-1) that returns structured output plus the updated transcript. No knowledge of the graph or the UI. |
| **Logging** | `logs/logger.py` | Appends every resolution to `logs/resolution_log.json` and computes tier-one vs. tier-two stats, independent of how a run was triggered (UI or `evaluate.py`). |

Each layer only talks to the one below it through a plain function call —
`app.py` calls `run_support_turn(conversation, message)` once per chat message,
which calls the agent functions, which call the Anthropic API. Nothing reaches
back up. `graph.new_conversation()` creates the empty conversation object the
UI keeps in `st.session_state` and passes back in on every turn.

## Routing pipeline

The pipeline is orchestrated as a LangGraph state graph (`graph/router_graph.py`):

```
customer_message
      │
      ▼
┌─────────────┐
│ tier_one    │  agents/tier_one.py
│ node        │  Answers ticket/registration status, how-the-platform-works
└──────┬──────┘  questions, refund *policy* Q&A, and CSV migration basics.
       │         Explicitly declines to resolve payment/payout disputes,
       │         cancellation compensation, repeated complaints, post-migration
       │         data problems, or security concerns. Returns a structured
       ▼         {response, can_resolve} — Tier-1 makes its own resolved/
       │         unresolved call, not just a free-text reply.
┌─────────────┐
│ confidence  │  agents/confidence.py
│ node        │  An independent judge that scores the Tier-1 response 0–100 on
└──────┬──────┘  how likely it is to fully resolve the issue (hedging language,
       │         explicit "can't help" statements, emotional/escalation-implying
       │         customer language), informed by Tier-1's own can_resolve flag.
       ▼
 can_resolve == false,
 OR score < 60? ──── no ──▶ END (resolved_by = "tier_one")
       │
       yes
       ▼
┌─────────────┐
│ tier_two    │  agents/tier_two.py
│ node        │  A senior specialist for payment/payout disputes, event
└──────┬──────┘  cancellation compensation, post-migration data recovery,
       │         and account security. Given the original message, what
       ▼         Tier-1 already said, and why it was escalated, so it never
     END          asks the customer to repeat themselves. (resolved_by = "tier_two")
```

Routing combines **two independent signals** rather than relying on a single
judge inferring tone from text: Tier-1's own honest self-assessment
(`can_resolve`) and a separate confidence score. Either one flagging the
issue as unresolved is enough to escalate — this catches both "Tier-1 knows
it can't help" cases and "Tier-1 sounded confident but the judge disagrees"
cases.

- **`agents/tier_one.py`** — `answer_as_tier_one(transcript, message)`. Calls the Anthropic
  API with a mock `lookup_registration` tool for ticket/registration-status questions,
  requests a structured `{response, can_resolve}` JSON output, and returns the updated
  transcript alongside it.
- **`agents/confidence.py`** — `score_confidence(customer_message, tier_one_response, tier_one_can_resolve)`
  and the `CONFIDENCE_THRESHOLD` (60) used to decide when to escalate.
- **`agents/tier_two.py`** — `answer_as_tier_two(transcript, customer_message, tier_one_response, escalation_reason)`.
  `tier_one_response`/`escalation_reason` are only used to build the initial context block the
  turn a case is first escalated; every later turn just extends the transcript.
- **`graph/router_graph.py`** — wires the steps together with LangGraph and exposes
  `new_conversation()` (a fresh, empty thread) and `run_support_turn(conversation, message)`
  (runs one turn, mutating `conversation` in place for the next call); also logs every run.
  `run_support_graph(customer_message)` is a single-shot convenience wrapper used by `evaluate.py`.
- **`logs/logger.py`** — appends each resolution to `logs/resolution_log.json` and
  computes tier-one vs. tier-two resolution stats.
- **`app.py`** — Streamlit UI: a "Live Support" tab that's an actual chat (via
  `st.chat_input`/`st.chat_message`) backed by one running `conversation` object in
  session state, and a "Dashboard" tab showing resolution stats and recent log entries.
- **`evaluate.py`** — runs every ticket in `data/tickets.json` through the graph
  (each as an isolated single-turn conversation) and reports routing accuracy against
  each ticket's `expected_tier`.
- **`data/tickets.json`** — 48 synthetic Tunyt support tickets used for evaluation,
  covering ticket status, platform info, refunds, payments, migration, and account
  categories.

All three agents use `claude-haiku-4-5` exclusively — fast and inexpensive, which
matters here since a single customer message can trigger up to three API calls.

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key
echo "ANTHROPIC_API_KEY=your-api-key-here" > .env

# 4. Run the app
streamlit run app.py
```

If you see `ModuleNotFoundError: No module named 'agents.tier_one'` (or similar
for `graph`/`logs`), it usually means another installed package is also named
`agents` and is shadowing this project's local `agents/` folder — this is more
likely if you're running a shared/base Python environment rather than the venv
above. Using the project's own virtual environment avoids the conflict entirely.

To run the offline accuracy evaluation instead of (or in addition to) the UI:

```bash
python evaluate.py
```

Note: each ticket makes 2–3 real Anthropic API calls (Tier-1, confidence
scoring, and sometimes Tier-2), so a full evaluation run over all 48 tickets
takes a few minutes and incurs real API usage.

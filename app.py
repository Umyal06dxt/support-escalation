import json
import os
from datetime import datetime, timezone

import anthropic
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from graph.router_graph import new_conversation, run_support_turn
from logs.logger import get_resolution_stats, LOG_FILE_PATH

load_dotenv()

st.set_page_config(
    page_title="Tunyt Support Escalation Console",
    page_icon="🎟️",
    layout="centered",
)

st.title("🎟️ Tunyt Support Escalation Console")
st.caption("Tiered agent routing for Tunyt — confidence-based escalation with full-context handoff.")

if not os.environ.get("ANTHROPIC_API_KEY"):
    st.error(
        "No `ANTHROPIC_API_KEY` found. Add it to a `.env` file in the project root "
        "(see README) and restart the app before submitting a message.",
        icon="⚠️",
    )

if "conversation" not in st.session_state:
    st.session_state.conversation = new_conversation()
    st.session_state.chat_log = []

live_tab, dashboard_tab = st.tabs(["Live Support", "Dashboard"])

with live_tab:
    st.write(
        "Chat as a customer would. If Tier-1 can't fully resolve something, it's "
        "escalated to Tier 2 automatically — and the whole thread carries over, so "
        "you never have to repeat yourself."
    )

    top_col1, top_col2 = st.columns([3, 1])
    if st.session_state.conversation["escalated"]:
        top_col1.badge("This conversation is with Tier 2", color="orange")
    elif st.session_state.chat_log:
        top_col1.badge("This conversation is with Tier 1", color="blue")
    if top_col2.button("New conversation"):
        st.session_state.conversation = new_conversation()
        st.session_state.chat_log = []
        st.rerun()

    for entry in st.session_state.chat_log:
        if entry["speaker"] == "customer":
            with st.chat_message("user"):
                st.write(entry["text"])
        elif entry["speaker"] == "error":
            with st.chat_message("assistant", avatar="🚫"):
                st.error(entry["text"], icon="🚫")
        else:
            tier = entry["tier"]
            avatar = "🎧" if tier == "tier_one" else "🛠️"
            with st.chat_message("assistant", avatar=avatar):
                st.badge(
                    "Tier 1" if tier == "tier_one" else "Tier 2 (escalated)",
                    color="blue" if tier == "tier_one" else "orange",
                )
                st.write(entry["text"])
                with st.expander("Why this routing?"):
                    st.progress(
                        max(0, min(100, entry["confidence_score"])),
                        text=f"Confidence: {entry['confidence_score']} / 100",
                    )
                    st.caption(entry["confidence_reason"])

    prompt = st.chat_input("e.g. Is my registration for REG1042 confirmed?")

    if prompt:
        st.session_state.chat_log.append({"speaker": "customer", "text": prompt})
        try:
            with st.spinner("Routing through Tier-1, confidence scoring, and escalation..."):
                result = run_support_turn(st.session_state.conversation, prompt)
            tier = result["resolved_by"]
            final_response = result["tier_two_response"] if tier == "tier_two" else result["tier_one_response"]
            st.session_state.chat_log.append(
                {
                    "speaker": "agent",
                    "tier": tier,
                    "text": final_response,
                    "confidence_score": result["confidence_score"],
                    "confidence_reason": result["confidence_reason"],
                }
            )
        except anthropic.AuthenticationError:
            st.session_state.chat_log.append(
                {
                    "speaker": "error",
                    "text": "Anthropic API authentication failed. Check that `ANTHROPIC_API_KEY` "
                    "in your `.env` file is valid.",
                }
            )
        except anthropic.APIConnectionError:
            st.session_state.chat_log.append(
                {
                    "speaker": "error",
                    "text": "Couldn't reach the Anthropic API. Check your network connection and try again.",
                }
            )
        except anthropic.APIStatusError as e:
            st.session_state.chat_log.append(
                {"speaker": "error", "text": f"Anthropic API error ({e.status_code}): {e.message}"}
            )
        except Exception as e:
            st.session_state.chat_log.append(
                {
                    "speaker": "error",
                    "text": f"Something went wrong before a response came back: {e}. "
                    "If `ANTHROPIC_API_KEY` is unset or invalid, that's the most likely cause.",
                }
            )
        st.rerun()

with dashboard_tab:
    st.write("Resolution stats across every query submitted in Live Support.")

    stats = get_resolution_stats()

    if stats["total"] == 0:
        st.info("No resolutions have been logged yet. Submit a message in Live Support to get started.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total resolved queries", stats["total"])
        col2.metric("Tier 1", f"{stats['tier_one']['count']} ({stats['tier_one']['percentage']}%)")
        col3.metric("Tier 2", f"{stats['tier_two']['count']} ({stats['tier_two']['percentage']}%)")

        chart_data = pd.DataFrame(
            {"Percentage": [stats["tier_one"]["percentage"], stats["tier_two"]["percentage"]]},
            index=["Tier 1", "Tier 2"],
        )
        st.bar_chart(chart_data)

        with st.container(border=True):
            st.markdown("#### Recent resolutions")
            with open(LOG_FILE_PATH, "r") as f:
                records = json.load(f)

            recent = list(reversed(records))[:10]
            df = pd.DataFrame(recent)
            if not df.empty:
                df = df.rename(
                    columns={
                        "timestamp": "Time",
                        "customer_message": "Message",
                        "resolved_by": "Resolved by",
                        "confidence_score": "Confidence",
                    }
                )
                df["Time"] = df["Time"].apply(
                    lambda ts: datetime.fromisoformat(ts)
                    .astimezone(timezone.utc)
                    .strftime("%Y-%m-%d %H:%M UTC")
                )
                df["Resolved by"] = df["Resolved by"].map({"tier_one": "Tier 1", "tier_two": "Tier 2"})
                st.dataframe(df, use_container_width=True, hide_index=True)

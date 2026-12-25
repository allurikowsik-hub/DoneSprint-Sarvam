
import streamlit as st

from pathlib import Path
from services.sarvam_client import generate_response
from services.procrastination_detector import detect_procrastination


st.set_page_config(
    page_title="DoneSprint",
    page_icon="⚡",
    layout="wide"
)

# Load system prompt
PROMPT_PATH = Path("prompts/system_prompt.txt")
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


# Sidebar
with st.sidebar:
    st.title("⚡ DoneSprint")
    st.caption("Your AI execution partner")

    st.divider()

    st.markdown("### Your approach")
    st.write("1. Understand your goal")
    st.write("2. Identify your blocker")
    st.write("3. Create an action plan")
    st.write("4. Start your first sprint")

    if st.button("Reset session"):
        st.session_state.messages = []
        st.session_state.analysis_result = None
        st.rerun()


# Main heading
st.title("Stop planning. Start finishing.")
st.caption("Your AI-powered task execution partner.")

st.divider()


# --------------------------------
# PROCRASTINATION DETECTION ENGINE
# --------------------------------

st.header("🔍 Understand what's stopping you")

st.write(
    "Describe something you have been postponing. "
    "DoneSprint will identify your blocker and suggest "
    "a practical first action."
)

with st.form("task_analysis_form"):
    task_input = st.text_area(
        "What have you been putting off?",
        placeholder=(
            "Example: I need to prepare for my Python "
            "interview, but I keep postponing it."
        ),
        height=120
    )

    analyze_button = st.form_submit_button(
        "Analyze my task ⚡",
        use_container_width=True
    )


if analyze_button:
    if not task_input.strip():
        st.warning("Please describe your unfinished task.")
    else:
        with st.spinner("Understanding your blocker..."):
            try:
                result = detect_procrastination(task_input)

                st.session_state.analysis_result = result

            except Exception:
                st.error(
                    "We couldn't analyze your task. "
                    "Please try again."
                )
                st.session_state.analysis_result = None


# Display analysis
result = st.session_state.analysis_result

if result:

    st.divider()
    st.subheader("Your task analysis")

    st.markdown("### " + result["task_summary"])

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Main blocker",
            result["blocker_category"].replace("_", " ").title()
        )

    with col2:
        st.metric(
            "AI confidence",
            f'{result["confidence"] * 100:.0f}%'
        )

    st.markdown("#### Why you might be stuck")
    st.write(result["blocker_explanation"])

    st.info(
        "💡 Suggested intervention: "
        + result["intervention"]
    )

    st.markdown("#### Your action plan")

    for index, step in enumerate(
        result["action_steps"], start=1
    ):
        st.write(f"**{index}.** {step}")

    st.success(
        "⚡ Your first action: " + result["first_action"]
    )

    st.caption(
        f'Estimated time: {result["estimated_minutes"]} minutes'
    )

    st.markdown("#### How will you know you succeeded?")
    st.write(result["success_criteria"])


st.divider()


# ----------------------------
# GENERAL AI CONVERSATION
# ----------------------------

st.header("💬 Talk to DoneSprint")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input(
    "Tell me what you need help completing..."
)

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        with st.spinner("DoneSprint is thinking..."):

            try:
                messages = [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    }
                ]

                messages.extend(
                    st.session_state.messages[-10:]
                )

                answer = generate_response(messages)

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception:
                st.error(
                    "Unable to contact the AI service. "
                    "Please check your connection and try again."
                )

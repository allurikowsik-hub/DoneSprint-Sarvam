
import streamlit as st
import time
import json
from pathlib import Path
from services.action_engine import propose_action, execute_action
from services.focus_sprint import create_sprint_plan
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


# -----------------------------
# DoneSprint Action Center
# -----------------------------

st.divider()
st.header("⚡ Action Center")
st.write("Tell DoneSprint what you want to accomplish. It will prepare an output for your approval.")

if "action_proposal" not in st.session_state:
    st.session_state.action_proposal = None

if "action_result" not in st.session_state:
    st.session_state.action_result = None

with st.form("action_center_form"):
    action_request = st.text_area(
        "What would you like DoneSprint to do?",
        placeholder="Example: Create Python interview questions for a fresher.",
        height=100
    )

    generate_button = st.form_submit_button("Prepare my action")

if generate_button:
    if not action_request.strip():
        st.warning("Please describe what you want DoneSprint to do.")
    else:
        st.session_state.action_proposal = None
        st.session_state.action_result = None

        with st.spinner("Preparing your action..."):
            try:
                st.session_state.action_proposal = propose_action(action_request)
            except Exception:
                st.error("Could not prepare the action. Please try again.")

proposal = st.session_state.action_proposal

if proposal:
    st.subheader("Review your proposed action")

    st.write("**Action:**", proposal["tool_name"])
    st.write("**Why this action?**", proposal["explanation"])
    st.write("**Arguments:**", proposal["arguments"])

    with st.expander("Preview generated content", expanded=True):
        st.markdown(proposal["generated_content"])

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Approve and save", type="primary"):
            try:
                result = execute_action(proposal)
                st.session_state.action_result = result
                st.session_state.action_proposal = None
            except Exception:
                st.error("Could not save the generated file.")

    with col2:
        if st.button("Cancel action"):
            st.session_state.action_proposal = None
            st.session_state.action_result = None

if st.session_state.action_result:
    result = st.session_state.action_result

    st.success(result["message"])

    st.download_button(
        label="Download your file",
        data=result["content"],
        file_name=Path(result["file_path"]).name,
        mime="text/markdown"
    )



# -----------------------------
# 15-Minute Interactive Focus Sprint
# -----------------------------

st.divider()
st.header("⏱️ 15-Minute Focus Sprint")
st.write("Work with DoneSprint for 15 minutes. Report progress, get help, and finish your task.")

# Initialize state
defaults = {
    "sprint_plan": None,
    "sprint_running": False,
    "sprint_paused": False,
    "sprint_completed": False,
    "sprint_end_time": None,
    "sprint_remaining": 900,
    "sprint_feedback": None,
    "sprint_chat": [],
    "sprint_step_done": [],
    "sprint_session_id": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# Reuse previous task analysis
previous_analysis = st.session_state.get("analysis_result") or {}

default_task = previous_analysis.get("task_summary", "")
default_action = previous_analysis.get("first_action", "")


# -----------------------------
# CREATE SPRINT
# -----------------------------

with st.form("focus_sprint_form"):
    sprint_task = st.text_input(
        "What do you want to work on?",
        value=default_task,
        placeholder="Example: Prepare for my Python interview"
    )

    sprint_action = st.text_area(
        "What is your first action?",
        value=default_action,
        placeholder="Example: Review Python data types"
    )

    prepare_sprint = st.form_submit_button(
        "Create my AI sprint plan"
    )


if prepare_sprint:
    if not sprint_task.strip():
        st.warning("Please enter your task.")

    else:
        with st.spinner("Sarvam is preparing your sprint..."):
            try:
                plan = create_sprint_plan(
                    sprint_task,
                    sprint_action
                )

                st.session_state.sprint_plan = plan
                st.session_state.sprint_running = False
                st.session_state.sprint_paused = False
                st.session_state.sprint_completed = False
                st.session_state.sprint_end_time = None
                st.session_state.sprint_remaining = 900
                st.session_state.sprint_feedback = None
                st.session_state.sprint_chat = []
                st.session_state.sprint_step_done = [
                    False for _ in plan["steps"]
                ]
                st.session_state.sprint_session_id = time.time_ns()

                st.rerun()

            except Exception as e:
                st.error("Could not prepare your sprint.")
                st.exception(e)


plan = st.session_state.sprint_plan


# -----------------------------
# DISPLAY SPRINT PLAN
# -----------------------------

if plan:

    st.subheader("🎯 Your sprint objective")
    st.info(plan["objective"])

    st.write("**Your action checklist**")

    completed_steps = 0

    for index, step in enumerate(plan["steps"]):

        checked = st.checkbox(
            step,
            value=st.session_state.sprint_step_done[index],
            key=f"sprint_step_{st.session_state.sprint_session_id}_{index}"
        )

        st.session_state.sprint_step_done[index] = checked

        if checked:
            completed_steps += 1

    total_steps = len(plan["steps"])

    progress = (
        completed_steps / total_steps
        if total_steps else 0
    )

    st.progress(progress)

    st.caption(
        f"{completed_steps} of {total_steps} steps completed"
    )

    with st.expander("Sprint guidance"):
        st.write("**Distraction rule:**", plan["distraction_rule"])
        st.write("**Success criteria:**", plan["success_criteria"])


    # -----------------------------
    # START SPRINT
    # -----------------------------

    if (
        not st.session_state.sprint_running
        and not st.session_state.sprint_completed
    ):
        if st.button(
            "▶ Start 15-minute sprint",
            type="primary"
        ):
            st.session_state.sprint_remaining = 900
            st.session_state.sprint_end_time = time.time() + 900
            st.session_state.sprint_running = True
            st.session_state.sprint_paused = False
            st.rerun()


    # -----------------------------
    # LIVE TIMER
    # -----------------------------

    @st.fragment(run_every="1s")
    def focus_sprint_timer():

        if not st.session_state.sprint_running:
            return

        if st.session_state.sprint_paused:
            remaining = st.session_state.sprint_remaining

        else:
            remaining = max(
                0,
                int(st.session_state.sprint_end_time - time.time())
            )

            st.session_state.sprint_remaining = remaining

        minutes, seconds = divmod(remaining, 60)

        st.subheader("🔥 Focus mode")

        st.progress(
            min((900 - remaining) / 900, 1.0)
        )

        st.markdown(
            f"<h1 style='text-align:center;font-size:64px;'>"
            f"{minutes:02d}:{seconds:02d}</h1>",
            unsafe_allow_html=True
        )

        if st.session_state.sprint_paused:
            st.warning("Sprint paused. Take your time.")

        else:
            st.caption("Stay focused. You are making progress.")

        col1, col2 = st.columns(2)

        with col1:
            if not st.session_state.sprint_paused:
                if st.button("⏸ Pause sprint"):
                    st.session_state.sprint_remaining = remaining
                    st.session_state.sprint_paused = True
                    st.rerun(scope="app")

            else:
                if st.button("▶ Resume sprint"):
                    st.session_state.sprint_end_time = (
                        time.time() + st.session_state.sprint_remaining
                    )
                    st.session_state.sprint_paused = False
                    st.rerun(scope="app")

        with col2:
            if st.button("End sprint"):
                st.session_state.sprint_running = False
                st.session_state.sprint_paused = False
                st.session_state.sprint_completed = True
                st.rerun(scope="app")

        if remaining <= 0:
            st.session_state.sprint_running = False
            st.session_state.sprint_paused = False
            st.session_state.sprint_completed = True
            st.rerun(scope="app")


    if st.session_state.sprint_running:
        focus_sprint_timer()


    # -----------------------------
    # LIVE ACCOUNTABILITY CHAT
    # -----------------------------

    if (
        st.session_state.sprint_running
        or st.session_state.sprint_completed
    ):

        st.divider()
        st.subheader("💬 Talk to your Focus Coach")

        st.caption(
            "Report progress, ask questions, or tell DoneSprint when you're stuck."
        )

        for message in st.session_state.sprint_chat:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        progress_message = st.chat_input(
            "Example: I finished step 1, but I'm stuck on step 2...",
            key="sprint_progress_chat"
        )

        if progress_message:

            st.session_state.sprint_chat.append({
                "role": "user",
                "content": progress_message
            })

            remaining = (
                max(
                    0,
                    int(st.session_state.sprint_end_time - time.time())
                )
                if st.session_state.sprint_running
                and not st.session_state.sprint_paused
                else st.session_state.sprint_remaining
            )

            completed = [
                plan["steps"][i]
                for i, done in enumerate(st.session_state.sprint_step_done)
                if done
            ]

            coach_prompt = f"""
You are DoneSprint's live 15-minute accountability coach.

The user is currently working on a task.

TASK:
{plan.get("objective", "")}

ORIGINAL TASK:
{default_task or sprint_task}

ACTION STEPS:
{json.dumps(plan["steps"])}

COMPLETED STEPS:
{json.dumps(completed)}

TIME REMAINING:
{remaining // 60} minutes and {remaining % 60} seconds.

YOUR RESPONSIBILITIES:
1. Understand the user's progress.
2. Acknowledge completed work.
3. If the user is stuck, identify the immediate obstacle.
4. Suggest one small practical next action.
5. If distracted, gently redirect them.
6. Never shame or pressure the user.
7. Keep responses concise and actionable.
8. Do not claim a step is completed unless the user confirms it.
9. Help the user make progress within the remaining time.

You are an execution partner, not a motivational chatbot.
"""

            conversation = [
                {
                    "role": "system",
                    "content": coach_prompt
                }
            ]

            conversation.extend(
                st.session_state.sprint_chat[-10:]
            )

            with st.spinner("Your Focus Coach is responding..."):
                try:
                    answer = generate_response(conversation)

                    st.session_state.sprint_chat.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception:
                    st.error(
                        "Could not get a response from your Focus Coach. "
                        "Your timer and progress are still saved."
                    )

            st.rerun()


    # -----------------------------
    # SPRINT COMPLETION
    # -----------------------------

    if st.session_state.sprint_completed:

        st.divider()
        st.subheader("🏁 Sprint reflection")

        st.write("How did your 15-minute sprint go?")

        feedback = st.radio(
            "Choose your result:",
            [
                "Completed my planned action",
                "Made partial progress",
                "I got stuck",
                "I need more time"
            ],
            key="sprint_final_feedback"
        )

        reflection = st.text_area(
            "What did you accomplish?",
            placeholder="Describe what you completed or what stopped you."
        )

        if st.button("Save sprint result", type="primary"):

            st.session_state.sprint_feedback = {
                "result": feedback,
                "reflection": reflection,
                "completed_steps": completed_steps,
                "total_steps": total_steps
            }

            st.session_state.sprint_completed = False
            st.session_state.sprint_running = False

            st.success("Your sprint result has been recorded!")

            st.rerun()


    # -----------------------------
    # LAST SPRINT RESULT
    # -----------------------------

    if st.session_state.sprint_feedback:

        st.info(
            f"Last sprint result: "
            f"{st.session_state.sprint_feedback['result']}"
        )

        st.caption(
            f"Progress: "
            f"{st.session_state.sprint_feedback['completed_steps']}/"
            f"{st.session_state.sprint_feedback['total_steps']} steps"
        )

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

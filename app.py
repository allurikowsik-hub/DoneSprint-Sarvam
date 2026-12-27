"""DoneSprint — Stop planning. Start finishing.

Main Streamlit entrypoint. Wires styles, session state, sidebar navigation,
and routes cleanly to the 7 modular DoneSprint workspace views.
"""

from __future__ import annotations

import sys

import streamlit as st

st.set_page_config(
    page_title="DoneSprint — AI Execution Partner",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _drop_project_modules() -> None:
    """Forget cached project modules so they are all re-imported from current source."""
    for name in list(sys.modules):
        if name.split(".")[0] in ("app", "services", "database") and name != "__main__":
            # `app.py` itself can be registered as "app"; never drop the running script.
            if getattr(sys.modules[name], "__file__", None) != __file__:
                sys.modules.pop(name, None)


# A redeploy without a restart can leave old modules in memory, which surfaces as
# ImportError for newly added names. Reload once; a real error still raises.
try:
    from app.auth_ui import ensure_authenticated_session, render_auth_gate  # noqa: E402
    from app.navigation import render_sidebar  # noqa: E402
    from app.state import hydrate_workflow_on_start, init_session_state  # noqa: E402
    from services.workflow_manager import workflow_request_scope  # noqa: E402
    from app.ui import inject_styles as _preload_ui  # noqa: E402,F401
except ImportError:
    _drop_project_modules()
    from app.auth_ui import ensure_authenticated_session, render_auth_gate  # noqa: E402
    from app.navigation import render_sidebar  # noqa: E402
    from app.state import hydrate_workflow_on_start, init_session_state  # noqa: E402
    from services.workflow_manager import workflow_request_scope  # noqa: E402
    from app.ui import inject_styles as _preload_ui  # noqa: E402,F401


def main() -> None:
    with workflow_request_scope():
        from app.ui import inject_styles

        inject_styles()
        init_session_state()

        session = ensure_authenticated_session()
        if session is None:
            render_auth_gate()
            return

        hydrate_workflow_on_start()
        page = render_sidebar()

        block_msg = str(st.session_state.get("workflow_block_notice") or "").strip()
        if block_msg:
            st.warning(f"🔒 {block_msg}")
            st.session_state["workflow_block_notice"] = ""

        from app.ui import (
            render_action_center,
            render_focus_sprint,
            render_overview,
            render_productivity_insights,
            render_settings,
            render_sprint_history,
            render_task_analysis,
        )

        routes = {
            "Overview": render_overview,
            "Task Analysis": render_task_analysis,
            "AI Action Center": render_action_center,
            "Focus Sprint": render_focus_sprint,
            "Sprint History": render_sprint_history,
            "Productivity Insights": render_productivity_insights,
            "Settings": render_settings,
        }
        renderer = routes.get(page, render_overview)
        renderer()


if __name__ == "__main__":
    main()

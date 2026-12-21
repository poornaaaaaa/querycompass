"""QueryCompass dashboard entry point: uv run streamlit run src/querycompass/ui/app.py

Holds only the shell: page setup, theme, header (workload selector) and navigation. Pages live in
views/ (not pages/: Streamlit auto-discovers a folder with that name and would run a page without
this shell), every database read is in data.py, and every colour and size is in theme.py.
"""

from __future__ import annotations

import streamlit as st

from querycompass.ui import components, data, theme

st.set_page_config(
    page_title="QueryCompass",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"Get help": None, "Report a bug": None, "About": None},
)
theme.inject()

PAGES = [
    st.Page("views/workload.py", title="Workload", url_path="workload", default=True),
    st.Page("views/plan_diff.py", title="Plan diff", url_path="plan-diff"),
    st.Page("views/verified.py", title="Predicted vs verified", url_path="verified"),
]

try:
    page = st.navigation(PAGES, position="hidden")
    components.header(PAGES, current=page)
    page.run()
except data.DataUnavailable as problem:
    components.show_empty("The dashboard cannot read the database", str(problem))

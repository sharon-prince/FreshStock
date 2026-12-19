import sys
import textwrap
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from waste_prediction import predict_waste_risk
from sales_forecasting import forecast_sales


# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="FreshStock",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = ["Dashboard", "Waste risk", "Sales forecast", "About"]

# Navigation lives in session state so dashboard buttons can switch pages.
st.session_state.setdefault("nav", "Dashboard")


def go_to(page):
    st.session_state["nav"] = page


# --------------------------------------------------
# THEME
# Contrast check (WCAG AA needs 4.5:1 for body text):
#   ink on bg ........ 15.6:1
#   muted on surface . 7.2:1
#   brand on surface . 6.4:1
#   white on brand ... 6.4:1
# --------------------------------------------------

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Figtree:wght@400;500;600;700&display=swap');

:root {
    --bg: #F4F7F5;
    --surface: #FFFFFF;
    --ink: #14231E;
    --ink-2: #3B4D46;
    --ink-3: #56685F;
    --line: #DCE5DF;
    --brand: #0F6B5F;
    --brand-deep: #0A4A42;
    --brand-tint: #E3F1EE;
    --high: #B42318;
    --high-tint: #FDECEA;
    --medium: #8A4B00;
    --medium-tint: #FDF3E1;
    --low: #0B6B3A;
    --low-tint: #E6F5EC;
    --radius: 14px;
}

html, body, .stApp, .stApp p, .stApp label, .stApp li,
.stApp button, .stApp input, .stApp textarea, .stApp select {
    font-family: 'Figtree', system-ui, sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--ink);
}

#MainMenu, footer { visibility: hidden; }

/* Hide the Deploy button and the top-right toolbar */
.stAppDeployButton, [data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    color: #214E40 !important;
}
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 4rem;
    max-width: 1200px;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--brand-deep);
    border-right: none;
}

[data-testid="stSidebar"] * {
    color: #EAF4EF;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.14);
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 4px;
    transition: background 0.15s ease;
}

/* Hide the radio circle; the highlighted row is the only selection indicator.
   The input is squashed rather than removed so keyboard focus still works. */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    overflow: hidden;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(255, 255, 255, 0.08);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(255, 255, 255, 0.16);
    font-weight: 700;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #C9E3D6 !important;
    opacity: 1 !important;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 4px 18px 4px;
}

.brand-mark {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
}

.brand-name {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 22px;
    font-weight: 700;
    color: #FFFFFF !important;
    line-height: 1.1;
}

.brand-tag {
    font-size: 13px;
    color: #C9E3D6 !important;
}

/* ---------- Page header ---------- */
.page-head {
    margin-bottom: 26px;
}

.page-head h1 {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 40px;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 6px 0;
    line-height: 1.15;
}

.page-head p {
    font-size: 17px;
    color: var(--ink-2);
    margin: 0;
    max-width: 680px;
}

h2, h3, h4 {
    color: var(--ink) !important;
    font-family: 'Figtree', system-ui, sans-serif;
    letter-spacing: -0.01em;
}

h3 { font-size: 22px !important; font-weight: 700 !important; }

.muted {
    color: var(--ink-3);
    font-size: 14px;
}

/* ---------- Surfaces ---------- */
div[data-testid="stForm"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 24px;
}

div[data-testid="stFileUploader"] section {
    background: var(--surface);
    border: 1.5px dashed #B9CBC2;
    border-radius: var(--radius);
}

/* ---------- Metrics ---------- */
div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 16px 18px;
}

div[data-testid="stMetricLabel"] p {
    color: var(--ink-3) !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

div[data-testid="stMetricValue"] {
    color: var(--ink) !important;
    font-weight: 700;
}

/* ---------- Buttons ---------- */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: var(--brand);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 600;
    font-size: 15px;
    transition: background 0.15s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: var(--brand-deep);
    color: #FFFFFF;
    border: none;
}

.stButton > button:focus-visible,
.stFormSubmitButton > button:focus-visible,
.stDownloadButton > button:focus-visible {
    outline: 3px solid #9ED6CB;
    outline-offset: 2px;
}

.stButton > button:disabled {
    background: #B7C7C0;
}

/* ---------- Status verdict ---------- */
.verdict {
    border-radius: var(--radius);
    padding: 22px 26px;
    margin: 8px 0 22px 0;
    border-left: 6px solid;
}

.verdict-label {
    font-family: 'Fraunces', Georgia, serif;
    font-size: 26px;
    font-weight: 700;
    margin-bottom: 4px;
}

.verdict-text {
    font-size: 16px;
}

.verdict.high   { background: var(--high-tint);   border-color: var(--high);   color: var(--high); }
.verdict.medium { background: var(--medium-tint); border-color: var(--medium); color: var(--medium); }
.verdict.low    { background: var(--low-tint);    border-color: var(--low);    color: var(--low); }

.verdict.high .verdict-text,
.verdict.medium .verdict-text,
.verdict.low .verdict-text {
    color: var(--ink);
}

/* ---------- Recommendations ---------- */
.rec {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    color: var(--ink);
    font-size: 16px;
}

.pill {
    flex-shrink: 0;
    font-size: 13px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    white-space: nowrap;
}

.pill.high   { background: var(--high-tint);   color: var(--high); }
.pill.medium { background: var(--medium-tint); color: var(--medium); }
.pill.low    { background: var(--low-tint);    color: var(--low); }

/* ---------- Helper blocks ---------- */
.callout {
    background: var(--brand-tint);
    border-radius: 12px;
    padding: 14px 18px;
    color: var(--brand-deep);
    font-size: 15px;
    margin-bottom: 18px;
}

.step-title {
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 4px;
}

.step-text {
    color: var(--ink-2);
    font-size: 15px;
    line-height: 1.55;
}

.footnote {
    color: var(--ink-3);
    font-size: 13px;
    margin-top: 16px;
}

/* ---------- Feature cards ---------- */
.feature-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 24px;
    height: 100%;
}

.feature-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: var(--brand-tint);
    color: var(--brand);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 16px;
}

.feature-icon svg {
    width: 22px;
    height: 22px;
}

.feature-title {
    font-size: 18px;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 8px;
}

.feature-description {
    font-size: 15px;
    line-height: 1.55;
    color: var(--ink-2);
}

/* ---------- Steps ---------- */
.steps {
    display: flex;
    gap: 16px;
}

.step {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 22px;
}

.step-num {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: var(--brand);
    color: #FFFFFF;
    font-weight: 700;
    font-size: 15px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 14px;
}

.step-title {
    font-size: 17px;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 6px;
}

.step-text {
    font-size: 15px;
    line-height: 1.55;
    color: var(--ink-2);
}

/* ---------- Dashboard brand block ---------- */
.brand-hero {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    gap: 6px;
    margin-bottom: 28px;
}

.brand-hero .brand-mark {
    width: 64px;
    height: 64px;
    border-radius: 18px;
    background: var(--surface);
    border: 1px solid var(--line);
    font-size: 32px;
    margin-bottom: 6px;
}

.brand-hero .brand-name {
    font-size: 50px;
    color: var(--brand-deep) !important;
}

.brand-hero .brand-tag {
    font-size: 20px;
    color: var(--ink-3) !important;
}

/* Widget labels, uploader text, and metric text */
.stApp label,
.stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stMarkdownContainer"] p {
    color: var(--ink) !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: var(--ink-2) !important;
}

[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"] * {
    color: var(--ink) !important;
}
[data-testid="stMetricLabel"] * {
    color: var(--ink-3) !important;
}

.explain {
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 18px;
    font-size: 15px;
    line-height: 1.55;
    color: var(--ink);
    border-left: 4px solid;
}

.explain.high   { background: var(--high-tint);   border-color: var(--high); }
.explain.medium { background: var(--medium-tint); border-color: var(--medium); }
.explain.low    { background: var(--low-tint);    border-color: var(--low); }
</style>
"""

st.markdown(STYLE, unsafe_allow_html=True)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def show(markup):
    st.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)


def page_header(title, subtitle):
    show(f"""
    <div class="page-head">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """)


RISK_COPY = {
    "High": (
        "High waste risk",
        "Much of this stock may expire before it sells. Act on the steps below today.",
    ),
    "Medium": (
        "Medium waste risk",
        "Some of this stock could expire before it sells. Plan to move it early.",
    ),
    "Low": (
        "Low waste risk",
        "This stock should sell through before it expires.",
    ),
}


def sidebar():
    st.sidebar.markdown(
        textwrap.dedent("""
        <div class="brand">
            <div class="brand-mark">🥬</div>
            <div>
                <div class="brand-name">FreshStock</div>
                <div class="brand-tag">Grocery inventory planning</div>
            </div>
        </div>
        """).strip(),
        unsafe_allow_html=True,
    )
    st.sidebar.radio("Menu", PAGES, key="nav", label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Decision support for stock handling. Results are estimates, "
        "so check them against your own knowledge."
    )


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

def render_dashboard():

    show("""
    <div class="brand-hero">
        <div class="brand-mark">🥬</div>
        <div class="brand-name">FreshStock</div>
        <div class="brand-tag">Grocery Inventory Planning</div>
    </div>
    """)
        
    page_header(
        "Good to see you",
        "Check whether incoming stock is at risk of expiring, "
        "and plan how much to order from your sales history.",
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            st.markdown("### Check waste risk")
            st.write(
                "Enter a delivery before it goes on the shelf. "
                "We'll tell you whether it's likely to expire unsold."
            )
            st.button(
                "Check waste risk",
                key="go_waste",
                type="primary",
                use_container_width=True,
                on_click=go_to,
                args=("Waste risk",),
            )

    with col2:
        with st.container(border=True):
            st.markdown("### Forecast sales")
            st.write(
                "Upload your daily sales history and see the expected "
                "sales for the next 1 to 30 days."
            )
            st.button(
                "Open sales forecast",
                key="go_sales",
                type="primary",
                use_container_width=True,
                on_click=go_to,
                args=("Sales forecast",),
            )

    
        # What FreshStock helps you do
    st.markdown("#### What FreshStock helps you do")
    st.markdown(
        "Explore how FreshStock supports better inventory decisions "
        "and helps businesses manage food waste."
    )

    feature1, feature2, feature3 = st.columns(3, gap="medium")

    with feature1:
        show("""
        <div class="feature-card">
            <div class="feature-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                </svg>
            </div>
            <div class="feature-title">Waste risk detection</div>
            <div class="feature-description">
                Classify inventory as Low, Medium, or High waste risk
                using machine learning.
            </div>
        </div>
        """)

    with feature2:
        show("""
        <div class="feature-card">
            <div class="feature-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>
                    <polyline points="16 7 22 7 22 13"/>
                </svg>
            </div>
            <div class="feature-title">Sales forecasting</div>
            <div class="feature-description">
                Estimate upcoming daily sales from historical patterns
                and forecasting models.
            </div>
        </div>
        """)

    with feature3:
        show("""
        <div class="feature-card">
            <div class="feature-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="10"/>
                    <path d="M8 12l3 3 5-6"/>
                </svg>
            </div>
            <div class="feature-title">Smart recommendations</div>
            <div class="feature-description">
                Get practical inventory suggestions based on predicted
                waste risk and stock conditions.
            </div>
        </div>
        """)

    st.markdown("")

    st.markdown("#### How it works")

    show("""
    <div class="steps">
        <div class="step">
            <div class="step-num">1</div>
            <div class="step-title">Enter the delivery</div>
            <div class="step-text">Category, quantity, shelf life, and whether the item is on promotion.</div>
        </div>
        <div class="step">
            <div class="step-num">2</div>
            <div class="step-title">Review the risk</div>
            <div class="step-text">See a Low, Medium, or High rating, with actions ranked by priority.</div>
        </div>
        <div class="step">
            <div class="step-num">3</div>
            <div class="step-title">Plan with forecasts</div>
            <div class="step-text">Upload past sales to estimate demand before you order.</div>
        </div>
    </div>
    """)

    

    st.markdown("")
    show("""
    <div class="footnote">
        Estimates are decision support, not guarantees. Use them alongside
        your own judgement about your stock.
    </div>
    """)


# --------------------------------------------------
# WASTE RISK
# --------------------------------------------------

def render_waste():
    page_header(
        "Waste risk",
        "Check a delivery when it arrives, before daily sales begin.",
    )

    left, right = st.columns([1.1, 1], gap="large")

    with left:
        with st.form("waste_prediction_form", border=False):
            st.markdown("### Delivery details")

            business_type = st.selectbox(
                "Business type",
                ["Restaurant", "Supermarket", "Cafeteria", "Cloud Kitchen"],
            )
            food_category = st.selectbox(
                "Food category",
                ["Bakery", "Dairy", "Fruits", "Meat", "Prepared Food", "Vegetables"],
            )
            purchase_quantity = st.number_input(
                "Units purchased", min_value=1, value=120, step=1
            )

            shelf_life_known = st.checkbox(
                "I know the shelf life of this stock", value=True
            )
            if shelf_life_known:
                shelf_life = st.number_input(
                    "Shelf life (days)",
                    min_value=1,
                    max_value=365,
                    value=5,
                    step=1,
                )
            else:
                shelf_life = np.nan
                st.caption(
                    "Without a shelf life, the check uses the category "
                    "pattern instead."
                )

            promotion = st.selectbox("Is this item on promotion?", ["No", "Yes"])

            month = st.selectbox(
                "Month received",
                list(range(1, 13)),
                index=0,
                format_func=lambda x: pd.Timestamp(
                    year=2025, month=x, day=1
                ).strftime("%B"),
            )

            submitted = st.form_submit_button(
                "Check waste risk", type="primary", use_container_width=True
            )

    with right:
        if not submitted:
            show("""
            <div class="callout">
                Fill in the delivery details and select <b>Check waste risk</b>.
                The result and suggested actions appear here.
            </div>
            """)
            return

        inventory_record = {
            "Business_Type": business_type,
            "Food_Category": food_category,
            "Purchase_Quantity": purchase_quantity,
            "Shelf_Life_Days": shelf_life,
            "Promotion": promotion,
            "Month": month,
        }

        try:
            result = predict_waste_risk(inventory_record)
        except Exception as e:
            st.error(f"We couldn't check this delivery. {e}")
            return

        level = result["Predicted_Waste_Level"]
        label, text = RISK_COPY.get(
            level, (f"{level} waste risk", "Review the actions below.")
        )
        key = level.lower()

        show(f"""
        <div class="verdict {key}">
            <div class="verdict-label">{label}</div>
            <div class="verdict-text">{text}</div>
        </div>
        """)


        st.markdown("#### Understanding this result")

        risk_explanations = {
            "High": (
                "The model classified this delivery as having a high "
                "waste risk. Review the stock quantity and shelf life, "
                "and consider preventive actions early."
            ),
            "Medium": (
                "The model identified a moderate waste risk. Monitor "
                "stock movement and review inventory levels regularly."
            ),
            "Low": (
                "The model classified this delivery as having a low "
                "waste risk. Continue normal stock monitoring and "
                "follow appropriate storage practices."
            ),
        }

        show(f"""
<div class="explain {key}">
    {risk_explanations.get(level, "Review the suggested actions for this prediction.")}
</div>
""")


        st.markdown("#### Suggested actions")
        for rec in result["Recommendations"]:
            priority = rec["Priority"]
            pkey = priority.lower()
            show(f"""
            <div class="rec">
                <span class="pill {pkey}">{priority} priority</span>
                <span>{rec['Recommendation']}</span>
            </div>
            """)

        show("""
        <div class="footnote">
            Based on a synthetic training dataset. Review these actions
            before you act on them.
        </div>
        """)


# --------------------------------------------------
# SALES FORECAST
# --------------------------------------------------

def sales_chart(history, forecast_df, last_date, last_sales):
    hist = pd.DataFrame({
        "Date": history.index,
        "Sales": history.values,
        "Series": "Historical",
    })
    fc = pd.DataFrame({
        "Date": [last_date] + list(forecast_df["Forecast_Date"]),
        "Sales": [last_sales] + list(forecast_df["Predicted_Sales"]),
        "Series": "Forecast",
    })
    data = pd.concat([hist, fc], ignore_index=True)

    chart = (
        alt.Chart(data)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b")),
            y=alt.Y("Sales:Q", title="Sales"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Historical", "Forecast"],
                    range=["#0F6B5F", "#C2410C"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                scale=alt.Scale(
                    domain=["Historical", "Forecast"],
                    range=[[1, 0], [6, 4]],
                ),
                legend=None,
            ),
        )
        .properties(height=320)
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="#E3EAE6",
            domainColor="#DCE5DF",
            labelColor="#3B4D46",
            titleColor="#3B4D46",
            labelFontSize=13,
        )
        .configure_legend(labelColor="#14231E", labelFontSize=13)
    )
    st.altair_chart(chart, use_container_width=True)


def render_sales():
    page_header(
        "Sales forecast",
        "Upload your daily sales history to estimate upcoming sales.",
    )

    uploaded_file = st.file_uploader(
        "Upload your sales file (CSV)",
        type=["csv"],
        help="One date column and one sales column. At least 14 consecutive days.",
    )

    if uploaded_file is None:
        show("""
        <div class="callout">
            <b>Your file needs two columns:</b> a date and daily sales.
            At least 14 days of consecutive records are required.
        </div>
        """)
        return

    try:
        uploaded_df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"We couldn't read this file. {e}")
        return

    if len(uploaded_df.columns) < 2:
        st.error("Your file needs at least two columns: a date and sales.")
        return

    st.success(f"Loaded {uploaded_file.name} with {len(uploaded_df)} rows.")
    st.caption(
        "Choose a date column, a sales column, and a forecast period, "
        "then generate your forecast."
    )

    with st.expander("Preview your data", expanded=False):
        st.dataframe(uploaded_df.head(8), use_container_width=True, hide_index=True)

    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        date_column = st.selectbox("Date column", uploaded_df.columns)
    sales_options = [c for c in uploaded_df.columns if c != date_column]
    with col2:
        sales_column = st.selectbox("Sales column", sales_options)
    with col3:
        horizon = st.selectbox(
            "Forecast period",
            [1, 7, 14, 30],
            format_func=lambda x: "1 day" if x == 1 else f"{x} days",
        )

    if not st.button("Generate forecast", type="primary", use_container_width=False):
        st.caption("The forecast starts the day after your last historical date.")
        return

    sales_data = uploaded_df[[date_column, sales_column]].copy()
    sales_data[date_column] = pd.to_datetime(sales_data[date_column], errors="coerce")
    sales_data[sales_column] = pd.to_numeric(sales_data[sales_column], errors="coerce")

    if sales_data.isna().any().any():
        st.error(
            "Some dates or sales values are missing or invalid. "
            "Fix them in your file and upload it again."
        )
        return

    sales_series = pd.Series(
        sales_data[sales_column].values,
        index=sales_data[date_column],
    )

    try:
        forecast_df = forecast_sales(sales_series, horizon=horizon)
    except ValueError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Forecasting failed: {e}")
        return

    last_date = sales_series.index.max()
    last_sales = sales_series.loc[last_date]
    first_forecast = forecast_df.iloc[0]["Predicted_Sales"]
    total_forecast = forecast_df["Predicted_Sales"].sum()
    average_forecast = forecast_df["Predicted_Sales"].mean()

    

    st.markdown("### Results")

    m1, m2, m3 = st.columns(3, gap="medium")
    m1.metric("Last recorded date", last_date.strftime("%d %b %Y"))
    m2.metric(
        "First forecast date",
        forecast_df.iloc[0]["Forecast_Date"].strftime("%d %b %Y"),
    )
    m3.metric("Forecast period", "1 day" if horizon == 1 else f"{horizon} days")

    m4, m5, m6 = st.columns(3, gap="medium")
    m4.metric("Last recorded sales", f"{last_sales:,.2f}")
    m5.metric("Next-day forecast", f"{first_forecast:,.2f}")
    if horizon > 1:
        m6.metric("Total forecast sales", f"{total_forecast:,.2f}")
    else:
        m6.metric("Average daily forecast", f"{average_forecast:,.2f}")

    st.markdown("#### Trend")
    history = sales_series.sort_index().tail(30)
    sales_chart(history, forecast_df, last_date, last_sales)
    st.caption("Solid line: past sales. Dashed line: forecast.")

    st.markdown("#### Forecast details")
    display_forecast = forecast_df.copy()
    display_forecast["Forecast_Date"] = display_forecast["Forecast_Date"].dt.strftime("%d %b %Y")
    display_forecast["Predicted_Sales"] = display_forecast["Predicted_Sales"].map(
        lambda x: f"{x:,.2f}"
    )
    st.dataframe(display_forecast, use_container_width=True, hide_index=True)

    st.download_button(
        "Download forecast (CSV)",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name="freshstock_sales_forecast.csv",
        mime="text/csv",
    )

    if horizon > 1:
        st.warning(
            "Forecasts beyond one day are built step by step, so small errors "
            "can add up. Treat longer forecasts as a rough guide."
        )

    st.markdown(
        '<div class="footnote">The model was evaluated for one-day-ahead '
        "forecasting. Accuracy for longer periods hasn't been independently "
        "validated.</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

def render_about():
    page_header(
        "About FreshStock",
        "A machine learning prototype that helps grocery teams reduce "
        "waste and plan stock.",
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        with st.container(border=True):
            st.markdown("### Waste risk")
            st.write(
                "Rates each delivery as Low, Medium, or High risk, "
                "then lists actions ranked by priority."
            )
            st.caption("Model: Logistic Regression")
    with col2:
        with st.container(border=True):
            st.markdown("### Sales forecast")
            st.write(
                "Estimates future daily sales from your historical "
                "records, for 1, 7, 14, or 30 days."
            )
            st.caption("Model: Random Forest Regressor")

    st.markdown("### Things to keep in mind")
    st.markdown(
        """
- The food-waste training data is synthetic.
- Sales data is daily totals, not individual products.
- The sales model was evaluated for one-day forecasts only.
- Longer forecasts can accumulate errors.
- Results are estimates. A person should review them before acting.
        """
    )

    st.markdown(
        '<div class="footnote">FreshStock is an academic decision-support prototype.</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# ROUTER
# --------------------------------------------------

sidebar()

current = st.session_state["nav"]

if current == "Dashboard":
    render_dashboard()
elif current == "Waste risk":
    render_waste()
elif current == "Sales forecast":
    render_sales()
else:
    render_about()

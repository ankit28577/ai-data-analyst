import io
import os
import re
import html
import json
import warnings
import textwrap
import numpy as np
import pandas as pd
import requests
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

st.set_page_config(page_title="DataMind AI - AI Data Analyst", page_icon="📊", layout="wide")

# ------------------------------------------------------------------
# Configuration (API key is read from Streamlit Secrets or environment)
# ------------------------------------------------------------------
API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
ACCENTS = {"Teal": ("#0d9488", "#115e59"), "Blue": ("#2563eb", "#1e3a8a"),
           "Purple": ("#7c3aed", "#4c1d95"), "Orange": ("#ea580c", "#9a3412")}
VALUE_HINTS = ["sales", "revenue", "amount", "total", "profit", "price", "cost", "value", "income"]

CSS = """
<style>
.hero {background: linear-gradient(120deg, __A__, __B__); padding: 1.5rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2.1rem;}
.hero p {color: rgba(255,255,255,.92); margin: .35rem 0 0 0; font-size: 1.02rem;}
.badge {display: inline-block; background: rgba(255,255,255,.2); color: #fff; border-radius: 999px;
        padding: .15rem .8rem; font-size: .82rem; margin-top: .7rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.22);
        border-left: 5px solid __A__; border-radius: 14px; padding: .8rem 1rem;}
div[data-baseweb="tab-highlight"] {background-color: __A__ !important;}
.stTabs [data-baseweb="tab"] {font-weight: 600; padding: .55rem 1.1rem;}
.stButton > button, .stDownloadButton > button {border-radius: 10px; border: 1px solid __A__; font-weight: 600;}
.stButton > button:hover, .stDownloadButton > button:hover {background: __A__; color: #fff; border-color: __A__;}
.card {background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.22); border-radius: 14px; padding: 1rem 1.2rem;}
.card h4 {margin: 0 0 .3rem 0; color: __A__;}
.insight {background: rgba(128,128,128,.08); border-left: 5px solid __A__; border-radius: 10px;
          padding: .65rem 1rem; margin: .45rem 0;}
</style>
"""


# ------------------------------------------------------------------
# Data loading and cleaning
# ------------------------------------------------------------------
@st.cache_data
def load_data(data, name):
    """Read CSV or Excel (.xlsx) bytes into a DataFrame."""
    buf = io.BytesIO(data)
    if name.lower().endswith(".xlsx"):
        return pd.read_excel(buf, sheet_name=0)
    return pd.read_csv(buf)


def clean_data(df, drop_duplicates=True, fill_missing=True):
    df = df.copy()
    report = {"rows_before": len(df), "duplicates_removed": 0, "missing_filled": 0}
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = before - len(df)
    if fill_missing:
        report["missing_filled"] = int(df.isnull().sum().sum())
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    mode = df[col].mode()
                    df[col] = df[col].fillna(mode[0] if len(mode) else "Unknown")
    report["rows_after"] = len(df)
    return df, report


def dataset_overview(df):
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "numeric": df.select_dtypes(include=np.number).columns.tolist(),
        "categorical": df.select_dtypes(exclude=np.number).columns.tolist(),
        "missing": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def find_outliers(df, col):
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    mask = (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)
    return df[mask]


# ------------------------------------------------------------------
# Automatic insights
# ------------------------------------------------------------------
def parse_dates(series):
    """Parse a column as dates, trying day-first formats (e.g. 25-12-2026) as well."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = pd.to_datetime(series, errors="coerce")
        b = pd.to_datetime(series, errors="coerce", dayfirst=True)
    return a if a.notna().sum() >= b.notna().sum() else b


def detect_columns(df):
    """Guess the value column, date column and category columns of any dataset."""
    date = None
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            date = c
            break
    if date is None:
        for c in df.select_dtypes(exclude=np.number).columns:
            if any(k in c.lower() for k in ("date", "time", "day", "month")):
                if parse_dates(df[c]).notna().mean() > 0.9:
                    date = c
                    break
    num = [c for c in df.select_dtypes(include=np.number).columns
           if not (c.lower() == "id" or c.lower().endswith("id") or c.lower() == "index")]
    value = None
    for hint in VALUE_HINTS:
        value = next((c for c in num if hint in c.lower()), None)
        if value:
            break
    if value is None and num:
        value = max(num, key=lambda c: df[c].var() if df[c].notna().sum() > 1 else 0)
    cats = [c for c in df.select_dtypes(exclude=np.number).columns
            if c != date and 2 <= df[c].nunique() <= 20]
    return {"value": value, "date": date, "cats": cats, "num": num}


def generate_insights(df, report):
    cols = detect_columns(df)
    value, date, cats, num = cols["value"], cols["date"], cols["cats"], cols["num"]
    bullets, tables, trend = [], {}, None
    cards = [("Records", f"{len(df):,}")]
    if value is not None:
        s = df[value]
        total = s.sum()
        cards += [(f"Total {value}", f"{total:,.0f}"), (f"Average {value}", f"{s.mean():,.1f}")]
        bullets.append(f"Total {value} is {total:,.0f} across {len(df):,} records. The average per record is "
                       f"{s.mean():,.1f} and the highest single record is {s.max():,.0f}.")
        for cat in cats[:2]:
            g = df.groupby(cat)[value].sum().sort_values(ascending=False)
            tables[cat] = g
            if total > 0 and len(g) > 1:
                bullets.append(f"{g.index[0]} is the top {cat} with {g.iloc[0]:,.0f} ({g.iloc[0] / total:.1%} of total "
                               f"{value}), while {g.index[-1]} is the lowest with {g.iloc[-1]:,.0f} "
                               f"({g.iloc[-1] / total:.1%}).")
            if cat == cats[0]:
                cards.append((f"Top {cat}", str(g.index[0])))
        if date is not None:
            tmp = pd.DataFrame({"d": parse_dates(df[date]), "v": s}).dropna()
            if len(tmp) > 3:
                monthly = tmp.set_index("d")["v"].resample("MS").sum()
                last, note = tmp["d"].max(), ""
                if len(monthly) >= 4 and last.day < last.days_in_month:
                    monthly = monthly.iloc[:-1]
                    note = " (the latest incomplete month is excluded)"
                if len(monthly) >= 3:
                    trend = monthly
                    best, worst = monthly.idxmax(), monthly.idxmin()
                    n = len(monthly)
                    slope = np.polyfit(range(n), monthly.values, 1)[0]
                    change = slope * (n - 1) / monthly.mean() if monthly.mean() else 0
                    word = "an upward" if change > 0.1 else "a downward" if change < -0.1 else "a fairly stable"
                    bullets.append(f"Monthly {value} shows {word} trend{note}. The best month is {best:%b %Y} "
                                   f"({monthly[best]:,.0f}) and the weakest is {worst:%b %Y} ({monthly[worst]:,.0f}).")
                    cards.append(("Best month", f"{best:%b %Y}"))
    else:
        for cat in cats[:2]:
            vc = df[cat].value_counts()
            tables[cat] = vc
            n = int(vc.iloc[0])
            bullets.append(f"The most common {cat} is {vc.index[0]} with {n:,} record{'s' if n != 1 else ''}.")
    if len(num) >= 2:
        corr = df[num].corr()
        best = (0, None, None)
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                r = corr.loc[a, b]
                if pd.notna(r) and abs(r) > abs(best[0]):
                    best = (r, a, b)
        if best[1]:
            r = best[0]
            strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            bullets.append(f"The strongest relationship is between {best[1]} and {best[2]}: a {strength} "
                           f"{'positive' if r > 0 else 'negative'} correlation ({r:.2f}).")
    if value is not None and df[value].nunique() > 3:
        out = find_outliers(df, value)
        if len(out):
            bullets.append(f"{len(out)} unusual {value} values were found using the IQR method. They may be very "
                           f"large records or data errors, so they are worth checking.")
        else:
            bullets.append(f"No unusual {value} values were found using the IQR method.")
    bullets.append(f"Data quality: {report['duplicates_removed']} duplicate rows were removed and "
                   f"{report['missing_filled']} missing values were filled automatically.")
    return {"cols": cols, "cards": cards, "bullets": bullets, "tables": tables, "trend": trend}


# ------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------
def style_ax(ax, title):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if abs(v) >= 100 else f"{v:g}"))


def draw_bar(ax, series, title, color):
    ax.bar(series.index.astype(str), series.values, color=color)
    style_ax(ax, title)
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")


def draw_line(ax, series, title, color):
    ax.plot(range(len(series)), series.values, marker="o", color=color, linewidth=2)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([f"{d:%b %Y}" for d in series.index], rotation=35, ha="right")
    style_ax(ax, title)


def draw_hist(ax, values, title, color):
    ax.hist(values, bins=20, color=color, edgecolor="white")
    style_ax(ax, title)


def insight_charts(ins, df, color):
    """Return a list of (title, drawing function) used on screen and in the PDF report."""
    charts = []
    for cat, g in list(ins["tables"].items())[:1]:
        value = ins["cols"]["value"]
        label = f"Total {value} by {cat}" if value else f"Records by {cat}"
        charts.append((label, lambda ax, g=g, label=label: draw_bar(ax, g.head(10), label, color)))
    if ins["trend"] is not None:
        t = f"Monthly {ins['cols']['value']}"
        charts.append((t, lambda ax, t=t: draw_line(ax, ins["trend"], t, color)))
    col = ins["cols"]["value"] or (ins["cols"]["num"][0] if ins["cols"]["num"] else None)
    if col:
        t = f"Distribution of {col}"
        charts.append((t, lambda ax, t=t, col=col: draw_hist(ax, df[col], t, color)))
    return charts


# ------------------------------------------------------------------
# Export: Excel and PDF report
# ------------------------------------------------------------------
def build_excel(df, ins, report):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Cleaned Data", index=False)
        df.describe().T.round(2).to_excel(writer, sheet_name="Statistics")
        pd.DataFrame({"Key insights": ins["bullets"]}).to_excel(writer, sheet_name="Insights", index=False)
        writer.sheets["Insights"].column_dimensions["A"].width = 130
        pd.DataFrame({"Item": list(report.keys()), "Value": list(report.values())}).to_excel(
            writer, sheet_name="Cleaning Report", index=False)
        for cat, g in ins["tables"].items():
            name = re.sub(r"[\[\]:*?/\\]", "", f"By {cat}")[:31]
            g.rename("Total" if ins["cols"]["value"] else "Count").to_frame().to_excel(writer, sheet_name=name)
    return buf.getvalue()


def build_pdf(df, ins, info, report, accent):
    buf = io.BytesIO()
    W, H = 8.27, 11.69
    state = {}

    def new_page(first=False):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if first:
            ax.add_patch(Rectangle((0, 0.9), 1, 0.1, color=accent))
            ax.text(0.06, 0.953, "DataMind AI - Analysis Report", color="white", fontsize=20, fontweight="bold", va="center")
            ax.text(0.06, 0.918, "Generated automatically by the AI Data Analyst System", color="white", fontsize=10, va="center")
        state.update(fig=fig, ax=ax, y=0.86 if first else 0.94)

    with PdfPages(buf) as pdf:
        def put(text, size=10, bold=False, gap=0.024, color="#222222"):
            if state["y"] < 0.06:
                pdf.savefig(state["fig"])
                plt.close(state["fig"])
                new_page()
            state["ax"].text(0.06, state["y"], text, fontsize=size, fontweight="bold" if bold else "normal",
                             color=color, va="center")
            state["y"] -= gap

        new_page(first=True)
        put("Dataset summary", 13, True, 0.032, accent)
        for t in [f"Rows: {info['rows']:,}    Columns: {info['columns']}",
                  f"Numeric columns: {len(info['numeric'])}    Text columns: {len(info['categorical'])}",
                  f"Duplicate rows removed: {report['duplicates_removed']}    Missing values filled: {report['missing_filled']}"]:
            put(t)
        state["y"] -= 0.015
        put("Key insights", 13, True, 0.032, accent)
        for b in ins["bullets"]:
            for i, line in enumerate(textwrap.wrap(b, 98)):
                put(("-  " if i == 0 else "   ") + line, 9.5, gap=0.021)
            state["y"] -= 0.008
        pdf.savefig(state["fig"])
        plt.close(state["fig"])

        stats = df.describe().T.round(2)
        stats = stats.loc[:, [c for c in ["count", "mean", "std", "min", "50%", "max"] if c in stats.columns]].head(18)
        if len(stats):
            fig = plt.figure(figsize=(W, H))
            ax = fig.add_axes([0.2, 0.45, 0.74, 0.45])
            ax.axis("off")
            ax.set_title("Descriptive statistics", fontsize=13, fontweight="bold", color=accent, loc="left")
            cells = [[f"{v:,.2f}" for v in row] for row in stats.values]
            tbl = ax.table(cellText=cells, colLabels=list(stats.columns), rowLabels=list(stats.index), loc="upper center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8)
            tbl.scale(1, 1.5)
            pdf.savefig(fig)
            plt.close(fig)

        charts = insight_charts(ins, df, accent)
        if charts:
            fig = plt.figure(figsize=(W, H))
            axes = fig.subplots(len(charts), 1)
            axes = np.atleast_1d(axes)
            for ax, (_, fn) in zip(axes, charts):
                fn(ax)
            fig.subplots_adjust(hspace=0.75, top=0.93, bottom=0.08, left=0.12, right=0.95)
            fig.suptitle("Charts", fontsize=14, fontweight="bold", color=accent, x=0.06, ha="left")
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------------
# AI question answering
# ------------------------------------------------------------------
def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


def build_context(df):
    """Compact summary of the dataset that is sent to the LLM."""
    num = df.select_dtypes(include=np.number).columns.tolist()
    totals = {}
    for cat in df.select_dtypes(exclude=np.number).columns:
        if 1 < df[cat].nunique() <= 15:
            totals[cat] = df.groupby(cat)[num].sum().round(2).to_dict() if num else {}
    ctx = {
        "shape": list(df.shape),
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "numeric_summary": df.describe().round(2).to_dict(),
        "totals_by_category": totals,
        "sample_rows": df.head(5).to_dict(orient="records"),
    }
    return json.dumps(ctx, default=str)[:8000]


def call_llm(messages):
    key = get_api_key()
    if not key:
        return None, "No API key found."
    try:
        r = requests.post(API_URL, timeout=30, headers={"Authorization": f"Bearer {key}"},
                          json={"model": MODEL, "messages": messages, "temperature": 0.2})
        if r.status_code != 200:
            return None, f"{r.status_code}: {r.text[:200]}"
        return r.json()["choices"][0]["message"]["content"], None
    except Exception as e:
        return None, str(e)


def ask_ai(df, question):
    return call_llm([
        {"role": "system", "content": "You are a careful data analyst. Answer using only the dataset summary given. "
                                      "Be concise, give numbers, and say so if the data is not enough."},
        {"role": "user", "content": f"Dataset summary:\n{build_context(df)}\n\nQuestion: {question}"},
    ])


def ai_summary(ins):
    return call_llm([
        {"role": "system", "content": "You are a data analyst. Summarise the findings in 4 short bullet points in "
                                      "simple language for a non-technical reader. Do not invent new numbers."},
        {"role": "user", "content": "\n".join(ins["bullets"])},
    ])


def rule_based_answer(df, question):
    """Fallback used when the AI service is unavailable."""
    q = question.lower()
    num = df.select_dtypes(include=np.number).columns
    for col in df.columns:
        if col.lower() in q:
            if col in num:
                s = df[col]
                if "average" in q or "mean" in q:
                    return f"Average of {col}: {s.mean():.2f}"
                if "max" in q or "highest" in q:
                    return f"Highest {col}: {s.max()}"
                if "min" in q or "lowest" in q:
                    return f"Lowest {col}: {s.min()}"
                if "total" in q or "sum" in q:
                    return f"Total of {col}: {s.sum():.2f}"
            elif "unique" in q or "count" in q:
                return f"{col} has {df[col].nunique()} unique values."
    if "row" in q or "how many" in q:
        return f"The dataset has {len(df)} rows and {df.shape[1]} columns."
    return "I could not answer this offline. Mention a column name with words like average, max, min or total."


# ------------------------------------------------------------------
# User interface
# ------------------------------------------------------------------
with st.sidebar:
    st.header("1. Upload data")
    file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])
    st.header("2. Cleaning options")
    do_dup = st.checkbox("Remove duplicate rows", value=True)
    do_fill = st.checkbox("Fill missing values", value=True)
    st.header("3. Appearance")
    accent_name = st.selectbox("Accent colour", list(ACCENTS))
    st.caption("Tip: switch Light / Dark mode from the top-right menu (⋮) → Settings → Theme.")
    st.markdown("---")
    st.caption("AI model: " + MODEL)

ACC, ACC_DARK = ACCENTS[accent_name]
st.markdown(CSS.replace("__A__", ACC).replace("__B__", ACC_DARK), unsafe_allow_html=True)

if file is not None:
    data, name = file.getvalue(), file.name
elif st.session_state.get("use_sample") and os.path.exists("sales.csv"):
    with open("sales.csv", "rb") as f:
        data, name = f.read(), "sales.csv"
else:
    data, name = None, None

badge = f'<span class="badge">📄 {html.escape(name)}</span>' if name else ""
st.markdown(f'<div class="hero"><h1>📊 DataMind AI</h1>'
            f'<p>Your AI Data Analyst: upload a CSV or Excel file, get instant insights, charts and answers.</p>{badge}</div>',
            unsafe_allow_html=True)

if data is None:
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>1. Upload</h4>Upload any CSV or Excel file from the sidebar.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>2. Explore</h4>Automatic cleaning, statistics, insights and charts.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>3. Ask AI</h4>Ask questions in plain English and download a report.</div>', unsafe_allow_html=True)
    st.write("")
    if st.button("Try with sample sales data"):
        st.session_state["use_sample"] = True
        st.rerun()
    st.stop()

try:
    raw = load_data(data, name)
except Exception as e:
    st.error(f"Could not read this file: {e}")
    st.stop()

df, clean_report = clean_data(raw, do_dup, do_fill)
info = dataset_overview(df)
ins = generate_insights(df, clean_report)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "Insights", "Statistics", "Visualisation", "Ask AI", "Download"])

# --- Overview -----------------------------------------------------
with tab1:
    cells = df.shape[0] * df.shape[1]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{info['rows']:,}")
    c2.metric("Columns", info["columns"])
    c3.metric("Missing values (raw)", int(raw.isnull().sum().sum()))
    c4.metric("Duplicates removed", clean_report["duplicates_removed"])
    c5.metric("Completeness", f"{(1 - raw.isnull().sum().sum() / max(raw.shape[0] * raw.shape[1], 1)):.1%}")
    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.subheader("Column details")
    st.dataframe(pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values,
                               "unique values": df.nunique().values,
                               "missing (raw)": raw.reindex(columns=df.columns).isnull().sum().values}),
                 use_container_width=True)

# --- Insights -----------------------------------------------------
with tab2:
    st.subheader("Automatic insights")
    cols = st.columns(len(ins["cards"]))
    for col, (label, val) in zip(cols, ins["cards"]):
        col.metric(label, val)
    st.markdown("#### Key findings")
    for b in ins["bullets"]:
        st.markdown(f'<div class="insight">{html.escape(b)}</div>', unsafe_allow_html=True)
    charts = insight_charts(ins, df, ACC)
    if charts:
        st.markdown("#### Charts")
        for pair in range(0, len(charts), 2):
            cc = st.columns(2)
            for col, (_, fn) in zip(cc, charts[pair:pair + 2]):
                fig, ax = plt.subplots(figsize=(6, 3.6))
                fn(ax)
                fig.tight_layout()
                col.pyplot(fig)
                plt.close(fig)
    if st.button("Explain these insights with AI"):
        with st.spinner("Thinking..."):
            summary, err = ai_summary(ins)
        if summary:
            st.success(summary)
        else:
            st.warning(f"AI service unavailable ({err}). The key findings above are generated offline.")

# --- Statistics ---------------------------------------------------
with tab3:
    if info["numeric"]:
        st.subheader("Descriptive statistics")
        st.dataframe(df[info["numeric"]].describe().T, use_container_width=True)
        col = st.selectbox("Check outliers in column", info["numeric"])
        out = find_outliers(df, col)
        st.write(f"Outliers found in **{col}**: {len(out)} (IQR method)")
        if len(out):
            st.dataframe(out.head(20), use_container_width=True)
        if len(info["numeric"]) > 1:
            st.subheader("Correlation matrix")
            st.dataframe(df[info["numeric"]].corr().round(2), use_container_width=True)
    else:
        st.warning("No numeric columns found.")
    if info["categorical"]:
        st.subheader("Most common values")
        cat = st.selectbox("Text column", info["categorical"])
        st.dataframe(df[cat].value_counts().head(10).rename("count"), use_container_width=True)

# --- Visualisation ------------------------------------------------
with tab4:
    chart = st.selectbox("Chart type", ["Histogram", "Bar chart (category vs value)",
                                        "Line chart", "Scatter plot", "Correlation heatmap"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ok = True
    if chart == "Histogram" and info["numeric"]:
        c = st.selectbox("Column", info["numeric"])
        draw_hist(ax, df[c], f"Distribution of {c}", ACC)
    elif chart.startswith("Bar") and info["categorical"] and info["numeric"]:
        cat = st.selectbox("Category column", info["categorical"])
        val = st.selectbox("Value column", info["numeric"])
        draw_bar(ax, df.groupby(cat)[val].sum().sort_values(ascending=False).head(15), f"Total {val} by {cat}", ACC)
    elif chart == "Line chart" and info["numeric"]:
        c = st.selectbox("Column", info["numeric"])
        ax.plot(df[c].values, color=ACC, linewidth=1.8)
        style_ax(ax, f"{c} by row")
        ax.set_xlabel("Row index")
    elif chart == "Scatter plot" and len(info["numeric"]) > 1:
        x = st.selectbox("X axis", info["numeric"])
        y = st.selectbox("Y axis", info["numeric"], index=1)
        ax.scatter(df[x], df[y], alpha=0.6, color=ACC)
        style_ax(ax, f"{y} vs {x}")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
    elif chart == "Correlation heatmap" and len(info["numeric"]) > 1:
        corr = df[info["numeric"]].corr()
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(corr)))
        ax.set_yticklabels(corr.columns)
        fig.colorbar(im)
    else:
        ok = False
        st.warning("This chart needs different column types than the dataset has.")
    if ok:
        fig.tight_layout()
        st.pyplot(fig)
        png = io.BytesIO()
        fig.savefig(png, format="png", dpi=150, bbox_inches="tight")
        st.download_button("Download chart (PNG)", png.getvalue(), file_name="chart.png", mime="image/png")
    plt.close(fig)

# --- Ask AI -------------------------------------------------------
with tab5:
    st.subheader("Ask a question about your data")
    st.caption("Examples: Which product has the highest sales? What is the average price?")
    q = st.text_input("Your question")
    if st.button("Analyse") and q.strip():
        with st.spinner("Thinking..."):
            answer, err = ask_ai(df, q)
        if answer:
            st.success(answer)
        else:
            st.warning(f"AI service unavailable ({err}). Using offline mode.")
            st.info(rule_based_answer(df, q))

# --- Download -----------------------------------------------------
with tab6:
    st.subheader("Download your results")
    st.dataframe(pd.DataFrame({"Item": list(clean_report.keys()), "Value": list(clean_report.values())}),
                 use_container_width=True, hide_index=True)
    st.download_button("Download cleaned data (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_data.csv", mime="text/csv")
    st.markdown("#### Analysis report")
    st.caption("Creates a PDF report (summary, insights, statistics, charts) and an Excel workbook.")
    signature = (name, len(data), accent_name, do_dup, do_fill)
    if st.button("Generate PDF and Excel report"):
        with st.spinner("Building report..."):
            st.session_state["report_files"] = {
                "pdf": build_pdf(df, ins, info, clean_report, ACC),
                "xlsx": build_excel(df, ins, clean_report), "sig": signature}
    files = st.session_state.get("report_files")
    if files and files["sig"] == signature:
        d1, d2 = st.columns(2)
        d1.download_button("Download PDF report", files["pdf"], file_name="analysis_report.pdf", mime="application/pdf")
        d2.download_button("Download Excel report", files["xlsx"], file_name="analysis_report.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

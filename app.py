import os
import json
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="DataMind AI - AI Data Analyst", page_icon="📊", layout="wide")

# ------------------------------------------------------------------
# Configuration (API key is read from Streamlit Secrets or environment)
# ------------------------------------------------------------------
API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


# ------------------------------------------------------------------
# Data loading and cleaning
# ------------------------------------------------------------------
@st.cache_data
def load_data(file):
    """Read an uploaded CSV or Excel (.xlsx) file into a DataFrame."""
    if file.name.lower().endswith(".xlsx"):
        return pd.read_excel(file, sheet_name=0)
    return pd.read_csv(file)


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
# AI question answering
# ------------------------------------------------------------------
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


def ask_ai(df, question):
    key = get_api_key()
    if not key:
        return None, "No API key found."
    messages = [
        {"role": "system", "content": "You are a careful data analyst. Answer using only the dataset summary given. "
                                      "Be concise, give numbers, and say so if the data is not enough."},
        {"role": "user", "content": f"Dataset summary:\n{build_context(df)}\n\nQuestion: {question}"},
    ]
    try:
        r = requests.post(API_URL, timeout=30,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": MODEL, "messages": messages, "temperature": 0.2})
        if r.status_code != 200:
            return None, f"{r.status_code}: {r.text[:200]}"
        return r.json()["choices"][0]["message"]["content"], None
    except Exception as e:
        return None, str(e)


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
st.title("📊 DataMind AI - AI Data Analyst")
st.caption("Upload a CSV or Excel file, explore it, visualise it and ask questions in plain English.")

with st.sidebar:
    st.header("1. Upload data")
    file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])
    st.header("2. Cleaning options")
    do_dup = st.checkbox("Remove duplicate rows", value=True)
    do_fill = st.checkbox("Fill missing values", value=True)
    st.markdown("---")
    st.caption("AI model: " + MODEL)

if file is None:
    st.info("Upload a CSV or Excel file from the sidebar to begin (for example, sales.csv).")
    st.stop()

try:
    raw = load_data(file)
except Exception as e:
    st.error(f"Could not read this file: {e}")
    st.stop()
df, clean_report = clean_data(raw, do_dup, do_fill)
info = dataset_overview(df)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Statistics", "Visualisation", "Ask AI", "Download"])

# --- Overview -----------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", info["rows"])
    c2.metric("Columns", info["columns"])
    c3.metric("Missing values (raw)", int(raw.isnull().sum().sum()))
    c4.metric("Duplicates removed", clean_report["duplicates_removed"])
    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.subheader("Column types")
    st.write(pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values,
                           "missing (raw)": raw.reindex(columns=df.columns).isnull().sum().values}))

# --- Statistics ---------------------------------------------------
with tab2:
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

# --- Visualisation ------------------------------------------------
with tab3:
    chart = st.selectbox("Chart type", ["Histogram", "Bar chart (category vs value)",
                                        "Line chart", "Scatter plot", "Correlation heatmap"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ok = True
    if chart == "Histogram" and info["numeric"]:
        c = st.selectbox("Column", info["numeric"])
        ax.hist(df[c], bins=20, color="#20c7a5", edgecolor="white")
        ax.set_xlabel(c)
        ax.set_ylabel("Frequency")
    elif chart.startswith("Bar") and info["categorical"] and info["numeric"]:
        cat = st.selectbox("Category column", info["categorical"])
        val = st.selectbox("Value column", info["numeric"])
        grouped = df.groupby(cat)[val].sum().sort_values(ascending=False).head(15)
        ax.bar(grouped.index.astype(str), grouped.values, color="#46a0d5")
        ax.set_xlabel(cat)
        ax.set_ylabel(f"Total {val}")
        plt.xticks(rotation=45, ha="right")
    elif chart == "Line chart" and info["numeric"]:
        c = st.selectbox("Column", info["numeric"])
        ax.plot(df[c].values, color="#e07a5f")
        ax.set_xlabel("Row index")
        ax.set_ylabel(c)
    elif chart == "Scatter plot" and len(info["numeric"]) > 1:
        x = st.selectbox("X axis", info["numeric"])
        y = st.selectbox("Y axis", info["numeric"], index=1)
        ax.scatter(df[x], df[y], alpha=0.6, color="#6a5acd")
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

# --- Ask AI -------------------------------------------------------
with tab4:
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
with tab5:
    st.subheader("Download cleaned data")
    st.write(clean_report)
    st.download_button("Download cleaned CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_data.csv", mime="text/csv")

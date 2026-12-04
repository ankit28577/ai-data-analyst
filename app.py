import io
import os
import re
import time
import hmac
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
FILL_METHODS = ["Median / most frequent", "Mean / most frequent", "Zero / Unknown", "Drop rows with missing values", "Do not fill"]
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
def excel_sheets(data):
    """Names of all sheets in an Excel file."""
    try:
        return pd.ExcelFile(io.BytesIO(data)).sheet_names
    except Exception:
        return []


@st.cache_data
def load_data(data, name, sheet=None):
    """Read CSV or Excel (.xlsx) bytes into a DataFrame."""
    buf = io.BytesIO(data)
    if name.lower().endswith(".xlsx"):
        return pd.read_excel(buf, sheet_name=sheet if sheet else 0)
    return pd.read_csv(buf)


def clean_data(df, drop_duplicates=True, fill_method="Median / most frequent", drop_cols=None):
    df = df.copy()
    report = {"rows_before": len(df), "columns_dropped": 0, "duplicates_removed": 0,
              "missing_found": 0, "missing_method": fill_method, "rows_after": 0}
    if drop_cols:
        keep = [c for c in df.columns if c not in drop_cols]
        report["columns_dropped"] = df.shape[1] - len(keep)
        df = df[keep]
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        report["duplicates_removed"] = before - len(df)
    report["missing_found"] = int(df.isnull().sum().sum())
    if fill_method == "Drop rows with missing values":
        df = df.dropna()
    elif fill_method != "Do not fill":
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    if fill_method.startswith("Median"):
                        df[col] = df[col].fillna(df[col].median())
                    elif fill_method.startswith("Mean"):
                        df[col] = df[col].fillna(df[col].mean())
                    else:
                        df[col] = df[col].fillna(0)
                else:
                    mode = df[col].mode()
                    fill = "Unknown" if fill_method.startswith("Zero") or not len(mode) else mode[0]
                    df[col] = df[col].fillna(fill)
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


def monthly_series(df, date, value):
    """Monthly totals of `value`; the last month is dropped if it is incomplete."""
    tmp = pd.DataFrame({"d": parse_dates(df[date]), "v": df[value]}).dropna()
    if len(tmp) <= 3:
        return None, ""
    monthly = tmp.set_index("d")["v"].resample("MS").sum()
    last, note = tmp["d"].max(), ""
    if len(monthly) >= 4 and last.day < last.days_in_month:
        monthly = monthly.iloc[:-1]
        note = " (the latest incomplete month is excluded)"
    return (monthly if len(monthly) >= 3 else None), note


def forecast_series(monthly, steps):
    """Straight-line (linear regression) trend forecast for the next `steps` months."""
    x = np.arange(len(monthly))
    slope, intercept = np.polyfit(x, monthly.values, 1)
    fitted = slope * x + intercept
    ss_res = ((monthly.values - fitted) ** 2).sum()
    ss_tot = ((monthly.values - monthly.values.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    idx = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq="MS")
    pred = slope * np.arange(len(monthly), len(monthly) + steps) + intercept
    if monthly.min() >= 0:
        pred = np.maximum(pred, 0)
    return pd.Series(pred, index=idx), r2, slope


def detect_anomalies(df, cols, method="IQR", z=3.0):
    """Flag unusual values using the IQR rule or the Z-score rule."""
    flags = pd.DataFrame(False, index=df.index, columns=cols)
    for c in cols:
        s = df[c]
        if method == "IQR":
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            flags[c] = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        else:
            sd = s.std()
            flags[c] = ((s - s.mean()).abs() > z * sd) if sd and sd > 0 else False
    any_flag = flags.any(axis=1)
    out = df[any_flag].copy()
    labels = [", ".join(np.array(cols)[row]) for row in flags[any_flag].values]
    out.insert(0, "flagged_columns", labels)
    return out, flags


def pct_change(a, b):
    return round((b - a) / abs(a) * 100, 1) if a else np.nan


def compare_frames(a, b):
    """Compare two cleaned DataFrames: numeric columns and category totals."""
    rows = []
    common = [c for c in a.select_dtypes(include=np.number).columns
              if c in b.columns and pd.api.types.is_numeric_dtype(b[c])]
    for c in common:
        rows.append({"column": c, "mean A": round(a[c].mean(), 2), "mean B": round(b[c].mean(), 2),
                     "mean change %": pct_change(a[c].mean(), b[c].mean()),
                     "total A": round(a[c].sum(), 2), "total B": round(b[c].sum(), 2),
                     "total change %": pct_change(a[c].sum(), b[c].sum())})
    cols_a = detect_columns(a)
    value = cols_a["value"] if cols_a["value"] in common else None
    cat = next((c for c in cols_a["cats"] if c in b.columns), None)
    cat_table = None
    if value and cat:
        ga, gb = a.groupby(cat)[value].sum(), b.groupby(cat)[value].sum()
        cat_table = pd.DataFrame({"A": ga, "B": gb}).fillna(0)
        cat_table["change %"] = [pct_change(x, y) for x, y in zip(cat_table["A"], cat_table["B"])]
        cat_table = cat_table.sort_values("A", ascending=False)
    return {"numeric": pd.DataFrame(rows), "value": value, "cat": cat, "cat_table": cat_table,
            "only_a": [c for c in a.columns if c not in b.columns],
            "only_b": [c for c in b.columns if c not in a.columns]}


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
            monthly, note = monthly_series(df, date, value)
            if monthly is not None:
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
                   f"{report['missing_found']} missing values were found (handled by: {report['missing_method']}).")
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


def draw_forecast(ax, monthly, future, title, color):
    n = len(monthly)
    ax.plot(range(n), monthly.values, marker="o", color=color, linewidth=2, label="Actual")
    ax.plot([n - 1] + list(range(n, n + len(future))), [monthly.values[-1]] + list(future.values),
            marker="o", linestyle="--", color="#dc2626", linewidth=2, label="Forecast")
    labels = [f"{d:%b %Y}" for d in list(monthly.index) + list(future.index)]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    style_ax(ax, title)
    ax.legend(frameon=False)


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
        pd.DataFrame({"Item": list(report.keys()), "Value": [str(v) for v in report.values()]}).to_excel(
            writer, sheet_name="Cleaning Report", index=False)
        if ins["cols"]["value"]:
            out, _ = detect_anomalies(df, [ins["cols"]["value"]])
            if len(out):
                out.to_excel(writer, sheet_name="Anomalies", index=False)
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
                  f"Duplicate rows removed: {report['duplicates_removed']}    Missing values found: {report['missing_found']}"]:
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
# Export: PowerPoint presentation
# ------------------------------------------------------------------
def build_recommendations(ins, n_anomalies, future):
    """Simple rule-based suggestions that go on the last content slide."""
    recs = []
    value = ins["cols"]["value"]
    for cat, g in list(ins["tables"].items())[:1]:
        total = g.sum()
        if value and len(g) > 1 and total > 0:
            recs.append(f"Prioritise {g.index[0]}: it brings {g.iloc[0] / total:.0%} of total {value}.")
            recs.append(f"Review why {g.index[-1]} is the weakest {cat} (price, stock, demand or marketing).")
    if ins["trend"] is not None and len(ins["trend"]) >= 3:
        half = len(ins["trend"]) // 2
        if ins["trend"].iloc[-half:].mean() < ins["trend"].iloc[:half].mean():
            recs.append(f"Investigate the recent fall in monthly {value}: check promotions, seasonality and stock.")
        else:
            recs.append(f"Keep up the current momentum in monthly {value} and look for new growth areas.")
    if future is not None:
        recs.append(f"Plan for about {future.iloc[0]:,.0f} next month if the trend continues (rough estimate).")
    if n_anomalies:
        recs.append(f"Check the {n_anomalies} unusual records for data-entry errors before reporting totals.")
    recs.append("Confirm these findings with business knowledge before taking decisions.")
    return recs[:6]


def build_pptx(df, ins, info, report, accent, title, presenter, source_name):
    """Create a presentation (native charts + speaker notes) from the analysis."""
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_LEGEND_POSITION
    from pptx.enum.dml import MSO_LINE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.oxml.xmlchemy import OxmlElement

    def rgb(h):
        h = h.lstrip("#")
        return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    ACC, DARK, GREY, LIGHT, WHITE = rgb(accent), rgb("1F2937"), rgb("6B7280"), rgb("F3F4F6"), rgb("FFFFFF")
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = title
    prs.core_properties.author = presenter
    layout = prs.slide_layouts[5]  # "Title Only"
    state = {"n": 0}
    value, cols = ins["cols"]["value"], ins["cols"]

    def textbox(slide, x, y, w, h, paras, size=16, bold=False, color=DARK, align=PP_ALIGN.LEFT,
                anchor=MSO_ANCHOR.TOP, bullets=False):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(0.05)
        for i, text in enumerate(paras if isinstance(paras, list) else [paras]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(8)
            r = p.add_run()
            r.text = text
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, color
            if bullets:
                pPr = p._p.get_or_add_pPr()
                pPr.set("marL", "285750")
                pPr.set("indent", "-285750")
                bu = OxmlElement("a:buChar")
                bu.set("char", "•")
                pPr.append(bu)
        return box

    def card(slide, x, y, w, h, fill=LIGHT):
        shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shp.adjustments[0] = 0.06
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
        shp.line.fill.background()
        shp.shadow.inherit = False
        return shp

    def new_slide(slide_title, notes=""):
        slide = prs.slides.add_slide(layout)
        state["n"] += 1
        t = slide.shapes.title
        t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.9)
        t.text_frame.text = slide_title
        t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = t.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.runs[0].font.size, p.runs[0].font.bold, p.runs[0].font.color.rgb = Pt(30), True, DARK
        textbox(slide, 0.6, 7.0, 8, 0.3, f"DataMind AI  |  {source_name}", 10, color=GREY)
        textbox(slide, 11.7, 7.0, 1.0, 0.3, str(state["n"] + 1), 10, color=GREY, align=PP_ALIGN.RIGHT)
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def style_chart(chart, legend=False):
        chart.has_title = False
        chart.has_legend = legend
        if legend:
            chart.legend.position = XL_LEGEND_POSITION.BOTTOM
            chart.legend.include_in_layout = False
            chart.legend.font.size = Pt(12)
        chart.font.size = Pt(12)
        chart.font.color.rgb = DARK
        va, ca = chart.value_axis, chart.category_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = rgb("E5E7EB")
        va.tick_labels.number_format = "#,##0"
        va.tick_labels.number_format_is_linked = False
        va.format.line.fill.background()
        ca.has_major_gridlines = False
        ca.format.line.color.rgb = rgb("9CA3AF")

    def add_bar(slide, x, y, w, h, cats, vals):
        cd = CategoryChartData()
        cd.categories = [str(c) for c in cats]
        cd.add_series(value or "Count", [float(v) for v in vals])
        chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
        style_chart(chart)
        plot = chart.plots[0]
        plot.gap_width = 60
        plot.has_data_labels = True
        plot.data_labels.number_format = "#,##0"
        plot.data_labels.number_format_is_linked = False
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        plot.data_labels.font.size = Pt(11)
        plot.series[0].format.fill.solid()
        plot.series[0].format.fill.fore_color.rgb = ACC

    def add_lines(slide, x, y, w, h, cats, series_list, legend=False):
        cd = CategoryChartData()
        cd.categories = cats
        for nm, vals in series_list:
            cd.add_series(nm, vals)
        chart = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
        style_chart(chart, legend)
        for i, s_ in enumerate(chart.plots[0].series):
            colour = ACC if i == 0 else rgb("DC2626")
            s_.smooth = False
            s_.format.line.color.rgb = colour
            s_.format.line.width = Pt(3)
            if i == 1:
                s_.format.line.dash_style = MSO_LINE.DASH
            s_.marker.style = XL_MARKER_STYLE.CIRCLE
            s_.marker.size = 8
            s_.marker.format.fill.solid()
            s_.marker.format.fill.fore_color.rgb = colour
            s_.marker.format.line.color.rgb = colour

    def commentary(slide, heading, points, x=9.0, w=3.7):
        card(slide, x, 1.6, w, 5.1)
        textbox(slide, x + 0.2, 1.75, w - 0.4, 0.5, heading, 16, True, ACC)
        textbox(slide, x + 0.2, 2.35, w - 0.4, 4.2, points, 14, bullets=True)

    # ---- 1. Title slide ----
    slide = prs.slides.add_slide(layout)
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = ACC
    bg.line.fill.background()
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.9), Inches(2.3), Inches(11.5), Inches(1.5)
    t.text_frame.text = title
    t.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    t.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    f = t.text_frame.paragraphs[0].runs[0].font
    f.size, f.bold, f.color.rgb = Pt(44), True, WHITE
    textbox(slide, 0.9, 3.95, 11.5, 0.6, f"Analysis of {source_name}", 22, color=WHITE)
    textbox(slide, 0.9, 5.6, 11.5, 0.5, f"Presented by {presenter}   |   {pd.Timestamp.today():%d %B %Y}", 16, color=WHITE)
    slide.notes_slide.notes_text_frame.text = (
        f"Introduce yourself and the topic. This presentation summarises the analysis of {source_name}, "
        "created with the DataMind AI data analyst application.")

    # ---- 2. Dataset overview ----
    slide = new_slide("Dataset overview", "Explain what data was analysed: how many records and columns, and what period it covers.")
    kpis = [("Records", f"{info['rows']:,}"), ("Columns", str(info["columns"])),
            ("Numeric columns", str(len(info["numeric"]))), ("Text columns", str(len(info["categorical"])))]
    for i, (label, val) in enumerate(kpis):
        x = 0.6 + i * 3.1
        card(slide, x, 1.6, 2.9, 1.7)
        textbox(slide, x + 0.15, 1.75, 2.6, 0.9, val, 36, True, ACC, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
        textbox(slide, x + 0.15, 2.65, 2.6, 0.5, label, 14, color=GREY, align=PP_ALIGN.CENTER)
    lines = ["Columns: " + ", ".join(map(str, df.columns[:12])) + (" ..." if df.shape[1] > 12 else "")]
    if cols["date"]:
        d = parse_dates(df[cols["date"]]).dropna()
        if len(d):
            lines.append(f"Period covered: {d.min():%d %b %Y} to {d.max():%d %b %Y}")
    if value:
        lines.append(f"Main measure analysed: {value}")
    lines.append(f"Data cleaning: {report['duplicates_removed']} duplicate rows removed, {report['missing_found']} missing values handled")
    textbox(slide, 0.6, 3.8, 12.1, 3.0, lines, 18, bullets=True)

    # ---- 3. Key findings ----
    slide = new_slide("Key findings", "Read each finding aloud and explain it in your own words. These are generated automatically from the data.")
    textbox(slide, 0.6, 1.6, 12.1, 5.2, ins["bullets"][:-1][:6], 18, bullets=True)

    # ---- 4/5. Category charts ----
    for cat, g in list(ins["tables"].items())[:2]:
        g = g.head(10)
        total = float(ins["tables"][cat].sum())
        label = f"{value} by {cat}" if value else f"Records by {cat}"
        slide = new_slide(label, f"Point out the top and the lowest {cat} and what the difference may mean for the business.")
        add_bar(slide, 0.6, 1.6, 8.2, 5.2, g.index, g.values)
        pts = [f"Top {cat}: {g.index[0]} ({g.iloc[0]:,.0f})"]
        if len(ins["tables"][cat]) > 1:
            low = ins["tables"][cat]
            pts.append(f"Lowest {cat}: {low.index[-1]} ({low.iloc[-1]:,.0f})")
        if total > 0:
            pts.append(f"{g.index[0]} contributes {g.iloc[0] / total:.0%} of the total")
        commentary(slide, "What this shows", pts)

    # ---- 6. Trend ----
    future = None
    if ins["trend"] is not None:
        tr = ins["trend"]
        slide = new_slide(f"Monthly {value} trend", "Describe how the measure moves over time. Mention the best and the weakest month.")
        add_lines(slide, 0.6, 1.6, 8.2, 5.2, [f"{d:%b %Y}" for d in tr.index], [(value, [float(v) for v in tr.values])])
        pts = [f"Best month: {tr.idxmax():%b %Y} ({tr.max():,.0f})", f"Weakest month: {tr.idxmin():%b %Y} ({tr.min():,.0f})",
               f"Average per month: {tr.mean():,.0f}"]
        commentary(slide, "What this shows", pts)
        # ---- 7. Forecast ----
        if len(tr) >= 4:
            future, r2, slope = forecast_series(tr, 3)
            slide = new_slide(f"{value} forecast (next 3 months)",
                              "Explain that this is a simple straight-line trend, not a guarantee. Mention the fit quality.")
            n = len(tr)
            labels = [f"{d:%b %Y}" for d in list(tr.index) + list(future.index)]
            actual = [float(v) for v in tr.values] + [None] * len(future)
            fc = [None] * (n - 1) + [float(tr.values[-1])] + [float(v) for v in future.values]
            add_lines(slide, 0.6, 1.6, 8.2, 5.2, labels, [("Actual", actual), ("Forecast", fc)], legend=True)
            commentary(slide, "What this shows", [f"Next month: about {future.iloc[0]:,.0f}",
                                                  f"Trend: {slope:+,.0f} per month", f"Fit quality (R²): {r2:.2f}",
                                                  "Rough estimate based on past trend only"])

    # ---- 8. Anomalies ----
    n_anom = 0
    if value:
        out, _ = detect_anomalies(df, [value])
        n_anom = len(out)
        slide = new_slide("Unusual records (anomalies)", "Explain that unusual values may be genuine big orders or data-entry errors, so they should be checked.")
        textbox(slide, 0.6, 1.5, 12.1, 0.6, f"{n_anom} unusual {value} values were found using the IQR method ({n_anom / len(df):.1%} of rows).", 18)
        if n_anom:
            top = out.sort_values(value, ascending=False).head(5)
            show = ["flagged_columns"] + [c for c in df.columns[:4]]
            rows, ncol = len(top) + 1, len(show)
            tbl = slide.shapes.add_table(rows, ncol, Inches(0.6), Inches(2.4), Inches(12.1), Inches(0.5 * rows)).table
            for j, c in enumerate(show):
                cell = tbl.cell(0, j)
                cell.text = "Flagged in" if c == "flagged_columns" else str(c)
                cell.fill.solid()
                cell.fill.fore_color.rgb = ACC
                cell.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
                cell.text_frame.paragraphs[0].runs[0].font.bold = True
                cell.text_frame.paragraphs[0].runs[0].font.color.rgb = WHITE
            for i, (_, row) in enumerate(top.iterrows(), 1):
                for j, c in enumerate(show):
                    cell = tbl.cell(i, j)
                    cell.text = str(row[c])
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
                    run = cell.text_frame.paragraphs[0].runs[0]
                    run.font.size, run.font.color.rgb = Pt(13), DARK
            textbox(slide, 0.6, 2.6 + 0.5 * rows, 12.1, 0.5, "Showing the five highest unusual records.", 12, color=GREY)

    # ---- 9. Data quality ----
    slide = new_slide("Data quality and cleaning", "Explain what was done to prepare the data before the analysis.")
    items = [("Rows before cleaning", report["rows_before"]), ("Columns dropped", report["columns_dropped"]),
             ("Duplicate rows removed", report["duplicates_removed"]), ("Missing values found", report["missing_found"]),
             ("Missing-value method", report["missing_method"]), ("Rows after cleaning", report["rows_after"]),
             ("Rows used in this analysis", len(df))]
    tbl = slide.shapes.add_table(len(items) + 1, 2, Inches(0.6), Inches(1.6), Inches(8.2), Inches(0.5 * (len(items) + 1))).table
    tbl.columns[0].width, tbl.columns[1].width = Inches(4.7), Inches(3.5)
    for j, h in enumerate(["Step", "Result"]):
        cell = tbl.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACC
        r_ = cell.text_frame.paragraphs[0].runs[0]
        r_.font.size, r_.font.bold, r_.font.color.rgb = Pt(14), True, WHITE
    for i, (k, v) in enumerate(items, 1):
        for j, txt in enumerate([k, f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)]):
            cell = tbl.cell(i, j)
            cell.text = txt
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
            r_ = cell.text_frame.paragraphs[0].runs[0]
            r_.font.size, r_.font.color.rgb = Pt(14), DARK
    commentary(slide, "Why it matters", ["Clean data gives reliable totals and averages",
                                         "Duplicates can inflate sales figures", "Missing values can hide real patterns"])

    # ---- 10. Recommendations ----
    slide = new_slide("Suggested actions", "These suggestions are generated by simple rules from the findings. Review them and adapt them to the business situation.")
    textbox(slide, 0.6, 1.6, 12.1, 4.6, build_recommendations(ins, n_anom, future), 20, bullets=True)
    textbox(slide, 0.6, 6.4, 12.1, 0.4, "Auto-generated from the data. Please review before presenting.", 12, color=GREY)

    # ---- 11. Closing ----
    slide = prs.slides.add_slide(layout)
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = ACC
    bg.line.fill.background()
    slide.shapes._spTree.remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.9), Inches(2.6), Inches(11.5), Inches(1.4)
    t.text_frame.text = "Thank you"
    t.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    f = t.text_frame.paragraphs[0].runs[0].font
    f.size, f.bold, f.color.rgb = Pt(48), True, WHITE
    textbox(slide, 0.9, 4.1, 11.5, 0.6, "Questions and discussion", 22, color=WHITE)
    slide.notes_slide.notes_text_frame.text = "Invite questions. Be ready to explain how the data was cleaned and how the forecast works."

    buf = io.BytesIO()
    prs.save(buf)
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


def ask_ai(df, question, history=None):
    messages = [
        {"role": "system", "content": "You are a careful data analyst. Answer using only the dataset summary given. "
                                      "Be concise, give numbers, and say so if the data is not enough."},
        {"role": "user", "content": f"Dataset summary:\n{build_context(df)}"},
        {"role": "assistant", "content": "Understood. Ask your question."}]
    for q, a, _ in (history or [])[-4:]:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    messages.append({"role": "user", "content": question})
    return call_llm(messages)


def ai_summary(ins):
    return call_llm([
        {"role": "system", "content": "You are a data analyst. Summarise the findings in 4 short bullet points in "
                                      "simple language for a non-technical reader. Do not invent new numbers."},
        {"role": "user", "content": "\n".join(ins["bullets"])},
    ])


def rule_based_answer(df, question, ins=None):
    """Fallback used when the AI service is unavailable."""
    q = question.lower()
    if ins:
        for cat, g in ins["tables"].items():
            if cat.lower() in q or cat.lower() + "s" in q:
                if any(w in q for w in ("highest", "top", "best", "most", "max")):
                    return f"Top {cat}: {g.index[0]} ({g.iloc[0]:,.0f})"
                if any(w in q for w in ("lowest", "weakest", "worst", "least", "min")):
                    return f"Lowest {cat}: {g.index[-1]} ({g.iloc[-1]:,.0f})"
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
# Login
# ------------------------------------------------------------------
def get_users():
    """Users are stored in Streamlit Secrets: [users] name = "password"."""
    try:
        return {str(k): str(v) for k, v in dict(st.secrets["users"]).items()}
    except Exception:
        return {}


def inject_css(accent, dark):
    st.markdown(CSS.replace("__A__", accent).replace("__B__", dark), unsafe_allow_html=True)


def login_gate():
    users = get_users()
    if not users:
        return "guest"
    if st.session_state.get("user"):
        return st.session_state["user"]
    inject_css(*ACCENTS["Teal"])
    st.markdown('<div class="hero"><h1>📊 DataMind AI</h1><p>Please sign in to use the AI Data Analyst.</p></div>',
                unsafe_allow_html=True)
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in")
        if submitted:
            if st.session_state.get("fails", 0) >= 5:
                st.error("Too many failed attempts. Please refresh the page and try again.")
            elif username in users and hmac.compare_digest(users[username].encode(), password.encode()):
                st.session_state["user"] = username
                st.session_state["fails"] = 0
                st.rerun()
            else:
                st.session_state["fails"] = st.session_state.get("fails", 0) + 1
                time.sleep(1)
                st.error("Incorrect username or password.")
    st.stop()


# ------------------------------------------------------------------
# User interface
# ------------------------------------------------------------------
inject_css(*ACCENTS["Teal"])
user = login_gate()

with st.sidebar:
    if user != "guest":
        st.caption(f"Signed in as **{user}**")
        if st.button("Log out"):
            st.session_state.pop("user", None)
            st.rerun()
    app_mode = st.radio("App mode", ["General analysis", "Student analytics", "Network & services (ERNET)"],
                        help="Student analytics: results, toppers, attendance. Network & services: domains, uptime, tickets, trends.")
    st.header("1. Upload data")
    file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])
    data, name, sheet = None, None, None
    if file is not None:
        data, name = file.getvalue(), file.name
    elif st.session_state.get("use_sample") and os.path.exists("sales.csv"):
        with open("sales.csv", "rb") as f:
            data, name = f.read(), "sales.csv"
    if data is not None and name.lower().endswith(".xlsx"):
        sheets = excel_sheets(data)
        if len(sheets) > 1:
            sheet = st.selectbox("Excel sheet", sheets)
    st.header("2. Appearance")
    accent_name = st.selectbox("Accent colour", list(ACCENTS))
    st.caption("Tip: switch Light / Dark mode from the top-right menu (⋮) → Settings → Theme.")

ACC, ACC_DARK = ACCENTS[accent_name]
inject_css(ACC, ACC_DARK)

badge = f'<span class="badge">📄 {html.escape(name)}</span>' if name else ""
st.markdown(f'<div class="hero"><h1>📊 DataMind AI</h1>'
            f'<p>Your AI Data Analyst: upload a CSV or Excel file, get instant insights, charts and answers.</p>{badge}</div>',
            unsafe_allow_html=True)

if data is None:
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><h4>1. Upload</h4>Upload any CSV or Excel file from the sidebar.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><h4>2. Explore</h4>Cleaning, filters, insights, forecast and anomaly detection.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><h4>3. Ask AI</h4>Chat with your data and download a PDF or Excel report.</div>', unsafe_allow_html=True)
    st.write("")
    if st.button("Try with sample sales data"):
        st.session_state["use_sample"] = True
        st.rerun()
    st.stop()

try:
    raw = load_data(data, name, sheet)
except Exception as e:
    st.error(f"Could not read this file: {e}")
    st.stop()

if app_mode == "Student analytics":
    try:
        import students
    except ImportError:
        st.error("students.py was not found. Upload students.py to the same GitHub folder as app.py.")
        st.stop()
    students.render(raw, name, call_llm, ACC, user)
    st.stop()

if app_mode == "Network & services (ERNET)":
    try:
        import ernet
    except ImportError:
        st.error("ernet.py was not found. Upload ernet.py to the same GitHub folder as app.py.")
        st.stop()
    ernet.render(raw, name, call_llm, ACC, user)
    st.stop()

with st.sidebar:
    st.header("3. Cleaning options")
    do_dup = st.checkbox("Remove duplicate rows", value=True)
    fill_method = st.selectbox("Missing values", FILL_METHODS)
    drop_cols = st.multiselect("Drop columns", list(raw.columns))

df, clean_report = clean_data(raw, do_dup, fill_method, drop_cols)
if df.empty:
    st.error("No rows are left after cleaning. Change the cleaning options in the sidebar.")
    st.stop()

# --- Filters (apply to every tab except Compare) -------------------
cols0 = detect_columns(df)
dff = df
with st.sidebar:
    st.header("4. Filters")
    if cols0["date"]:
        dates = parse_dates(df[cols0["date"]])
        if dates.notna().any():
            lo, hi = dates.min().date(), dates.max().date()
            rng = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
            if isinstance(rng, (tuple, list)) and len(rng) == 2:
                dff = dff[(dates >= pd.Timestamp(rng[0])) & (dates <= pd.Timestamp(rng[1]))]
    for cat in cols0["cats"][:2]:
        options = sorted(df[cat].astype(str).unique())
        chosen = st.multiselect(cat, options, default=options)
        if chosen and len(chosen) < len(options):
            dff = dff[dff[cat].astype(str).isin(chosen)]
    st.caption(f"Showing {len(dff):,} of {len(df):,} rows")
    st.markdown("---")
    st.caption("AI model: " + MODEL)

if dff.empty:
    st.warning("No rows match the selected filters. Change the filters in the sidebar.")
    st.stop()

info = dataset_overview(dff)
ins = generate_insights(dff, clean_report)

tabs = st.tabs(["Overview", "Insights", "Statistics", "Visualisation", "Forecast", "Anomalies",
                "Compare", "Ask AI", "Download"])
tab_over, tab_ins, tab_stat, tab_viz, tab_fc, tab_anom, tab_cmp, tab_ask, tab_dl = tabs

# --- Overview -----------------------------------------------------
with tab_over:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{info['rows']:,}")
    c2.metric("Columns", info["columns"])
    c3.metric("Missing values (raw)", int(raw.isnull().sum().sum()))
    c4.metric("Duplicates removed", clean_report["duplicates_removed"])
    c5.metric("Completeness", f"{(1 - raw.isnull().sum().sum() / max(raw.shape[0] * raw.shape[1], 1)):.1%}")
    st.subheader("Data preview")
    st.dataframe(dff.head(20))
    with st.expander("Cleaning summary (before vs after)"):
        st.dataframe(pd.DataFrame({
            "Metric": ["Rows", "Columns", "Missing values", "Duplicate rows"],
            "Before cleaning": [len(raw), raw.shape[1], int(raw.isnull().sum().sum()), int(raw.duplicated().sum())],
            "After cleaning": [len(df), df.shape[1], int(df.isnull().sum().sum()), int(df.duplicated().sum())]}),
            hide_index=True)
    st.subheader("Column details")
    st.dataframe(pd.DataFrame({"column": dff.columns, "type": dff.dtypes.astype(str).values,
                               "unique values": dff.nunique().values,
                               "missing (raw)": raw.reindex(columns=dff.columns).isnull().sum().values}),
                 )

# --- Insights -----------------------------------------------------
with tab_ins:
    st.subheader("Automatic insights")
    cols = st.columns(len(ins["cards"]))
    for col, (label, val) in zip(cols, ins["cards"]):
        col.metric(label, val)
    st.markdown("#### Key findings")
    for b in ins["bullets"]:
        st.markdown(f'<div class="insight">{html.escape(b)}</div>', unsafe_allow_html=True)
    charts = insight_charts(ins, dff, ACC)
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
with tab_stat:
    if info["numeric"]:
        st.subheader("Descriptive statistics")
        st.dataframe(dff[info["numeric"]].describe().T)
        if len(info["numeric"]) > 1:
            st.subheader("Correlation matrix")
            st.dataframe(dff[info["numeric"]].corr().round(2))
    else:
        st.warning("No numeric columns found.")
    if info["categorical"]:
        st.subheader("Most common values")
        cat = st.selectbox("Text column", info["categorical"])
        st.dataframe(dff[cat].value_counts().head(10).rename("count"))

# --- Visualisation ------------------------------------------------
with tab_viz:
    chart = st.selectbox("Chart type", ["Histogram", "Bar chart (category vs value)",
                                        "Line chart", "Scatter plot", "Correlation heatmap"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ok = True
    if chart == "Histogram" and info["numeric"]:
        c = st.selectbox("Column", info["numeric"])
        draw_hist(ax, dff[c], f"Distribution of {c}", ACC)
    elif chart.startswith("Bar") and info["categorical"] and info["numeric"]:
        cat = st.selectbox("Category column", info["categorical"])
        val = st.selectbox("Value column", info["numeric"])
        draw_bar(ax, dff.groupby(cat)[val].sum().sort_values(ascending=False).head(15), f"Total {val} by {cat}", ACC)
    elif chart == "Line chart" and info["numeric"]:
        c = st.selectbox("Column", info["numeric"])
        ax.plot(dff[c].values, color=ACC, linewidth=1.8)
        style_ax(ax, f"{c} by row")
        ax.set_xlabel("Row index")
    elif chart == "Scatter plot" and len(info["numeric"]) > 1:
        x = st.selectbox("X axis", info["numeric"])
        y = st.selectbox("Y axis", info["numeric"], index=1)
        ax.scatter(dff[x], dff[y], alpha=0.6, color=ACC)
        style_ax(ax, f"{y} vs {x}")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
    elif chart == "Correlation heatmap" and len(info["numeric"]) > 1:
        corr = dff[info["numeric"]].corr()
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

# --- Forecast -----------------------------------------------------
with tab_fc:
    st.subheader("Sales forecast")
    st.caption("A simple straight-line trend is fitted to the monthly totals and extended into the future.")
    fdate = cols0["date"]
    fnums = [c for c in cols0["num"]]
    if not fdate or not fnums:
        st.info("Forecasting needs a date column and a numeric column. This dataset does not have both.")
    else:
        default = fnums.index(cols0["value"]) if cols0["value"] in fnums else 0
        fvalue = st.selectbox("Column to forecast", fnums, index=default)
        steps = st.slider("Months to forecast", 1, 6, 3)
        monthly, note = monthly_series(dff, fdate, fvalue)
        if monthly is None or len(monthly) < 4:
            st.warning("At least 4 complete months of data are needed for a forecast.")
        else:
            future, r2, slope = forecast_series(monthly, steps)
            m1, m2, m3 = st.columns(3)
            m1.metric(f"Next month ({future.index[0]:%b %Y})", f"{future.iloc[0]:,.0f}")
            m2.metric("Trend per month", f"{slope:+,.0f}")
            m3.metric("Fit quality (R²)", f"{r2:.2f}")
            fig, ax = plt.subplots(figsize=(8, 4))
            draw_forecast(ax, monthly, future, f"{fvalue}: actual and forecast", ACC)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(pd.DataFrame({"Month": [f"{d:%b %Y}" for d in future.index],
                                       f"Forecast {fvalue}": future.round(0).values}),
                         hide_index=True)
            if r2 < 0.3:
                st.warning("The trend fits the data weakly (low R²), so treat this forecast with caution.")
            st.caption("This is a basic trend forecast and does not include seasonality. Use it as a rough guide only." + note)

# --- Anomalies ----------------------------------------------------
with tab_anom:
    st.subheader("Anomaly detection")
    if not cols0["num"]:
        st.info("No numeric columns found.")
    else:
        default_cols = [cols0["value"]] if cols0["value"] else cols0["num"][:1]
        acols = st.multiselect("Columns to check", cols0["num"], default=default_cols)
        method = st.radio("Method", ["IQR", "Z-score"], horizontal=True)
        z = st.slider("Z-score threshold", 2.0, 4.0, 3.0, 0.5) if method == "Z-score" else 3.0
        if acols:
            out, flags = detect_anomalies(dff, acols, method, z)
            a1, a2 = st.columns(2)
            a1.metric("Anomalous rows", len(out))
            a2.metric("Share of rows", f"{len(out) / len(dff):.1%}")
            fig, ax = plt.subplots(figsize=(8, 3.6))
            series = dff[acols[0]].reset_index(drop=True)
            mask = flags[acols[0]].reset_index(drop=True).values
            ax.plot(series.index, series.values, color=ACC, linewidth=1, alpha=0.7)
            ax.scatter(series.index[mask], series.values[mask], color="#dc2626", s=28, zorder=3, label="Anomaly")
            style_ax(ax, f"{acols[0]} with anomalies highlighted")
            ax.set_xlabel("Row index")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            if len(out):
                st.dataframe(out)
                st.download_button("Download anomalies (CSV)", out.to_csv(index=False).encode("utf-8"),
                                   file_name="anomalies.csv", mime="text/csv")
            else:
                st.success("No anomalies were found with these settings.")
        else:
            st.info("Select at least one column to check.")

# --- Compare ------------------------------------------------------
with tab_cmp:
    st.subheader("Compare two datasets")
    mode = st.radio("Compare", ["First half vs second half of this file", "This file vs another file"], horizontal=True)
    st.caption("The comparison uses the cleaned data without the sidebar filters.")
    a = b = None
    label_a, label_b = "A", "B"
    if mode.startswith("First half"):
        if cols0["date"]:
            d = parse_dates(df[cols0["date"]])
            mid = d.median()
            a, b = df[d <= mid], df[d > mid]
            label_a, label_b = f"Up to {mid:%d %b %Y}", f"After {mid:%d %b %Y}"
        else:
            half = len(df) // 2
            a, b = df.iloc[:half], df.iloc[half:]
            label_a, label_b = "First half", "Second half"
    else:
        file2 = st.file_uploader("Upload the second file", type=["csv", "xlsx"], key="file2")
        if file2 is not None:
            try:
                raw2 = load_data(file2.getvalue(), file2.name, None)
                b, _ = clean_data(raw2, do_dup, fill_method, [c for c in drop_cols if c in raw2.columns])
                a, label_a, label_b = df, name, file2.name
            except Exception as e:
                st.error(f"Could not read the second file: {e}")
        else:
            st.info("Upload a second CSV or Excel file with similar columns.")
    if a is not None and b is not None and len(a) and len(b):
        k1, k2, k3 = st.columns(3)
        k1.metric(f"Rows ({label_a})", f"{len(a):,}")
        k2.metric(f"Rows ({label_b})", f"{len(b):,}")
        k3.metric("Change in rows", f"{pct_change(len(a), len(b))}%")
        cmp = compare_frames(a, b)
        if len(cmp["numeric"]):
            st.markdown("#### Numeric columns")
            st.dataframe(cmp["numeric"], hide_index=True)
        if cmp["cat_table"] is not None:
            st.markdown(f"#### Total {cmp['value']} by {cmp['cat']}")
            ct = cmp["cat_table"].head(10)
            fig, ax = plt.subplots(figsize=(8, 4))
            xs = np.arange(len(ct))
            ax.bar(xs - 0.2, ct["A"].values, width=0.4, color=ACC, label=label_a)
            ax.bar(xs + 0.2, ct["B"].values, width=0.4, color="#f59e0b", label=label_b)
            ax.set_xticks(xs)
            ax.set_xticklabels(ct.index.astype(str), rotation=35, ha="right")
            style_ax(ax, f"{cmp['value']} by {cmp['cat']}")
            ax.legend(frameon=False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(ct.round(1))
        if cmp["only_a"] or cmp["only_b"]:
            st.caption(f"Only in {label_a}: {', '.join(map(str, cmp['only_a'])) or '-'}   |   "
                       f"Only in {label_b}: {', '.join(map(str, cmp['only_b'])) or '-'}")

# --- Ask AI (chat style) --------------------------------------------
with tab_ask:
    st.subheader("Chat with your data")
    st.caption("Ask follow-up questions. If the AI service is unavailable, simple questions are answered offline.")
    sig = (name, len(data), len(dff))
    if st.session_state.get("chat_sig") != sig:
        st.session_state["chat_sig"] = sig
        st.session_state["chat"] = []
    history = st.session_state["chat"]

    def queue_question(text):
        st.session_state["pending_q"] = text

    examples = ["How many rows are there?"]
    value, cat = cols0["value"], (cols0["cats"][0] if cols0["cats"] else None)
    if value:
        examples.insert(0, f"What is the average {value}?")
    if value and cat:
        examples = [f"Which {cat} has the highest total {value}?", f"Which {cat} is the weakest?"] + examples
    st.markdown("**Try an example:**")
    ex_cols = st.columns(len(examples))
    for i, (col, text) in enumerate(zip(ex_cols, examples)):
        col.button(text, key=f"ex{i}", on_click=queue_question, args=(text,))
    with st.form("ask_form", clear_on_submit=True):
        typed = st.text_input("Your question")
        sent = st.form_submit_button("Analyse")
    question = st.session_state.pop("pending_q", None) or (typed.strip() if sent and typed.strip() else None)
    if question:
        with st.spinner("Thinking..."):
            answer, err = ask_ai(dff, question, history)
        mode_label = "AI"
        if not answer:
            answer, mode_label = rule_based_answer(dff, question, ins), f"offline mode ({err})"
        history.append((question, answer, mode_label))
    if history and st.button("Clear chat"):
        st.session_state["chat"] = []
        st.rerun()
    for q_, a_, m_ in reversed(history):
        with st.chat_message("user"):
            st.write(q_)
        with st.chat_message("assistant"):
            st.write(a_)
            st.caption(f"Answered by: {m_}")

# --- Download -----------------------------------------------------
with tab_dl:
    st.subheader("Download your results")
    st.dataframe(pd.DataFrame({"Item": list(clean_report.keys()), "Value": [str(v) for v in clean_report.values()]}),
                 hide_index=True)
    st.download_button("Download cleaned data (CSV)", dff.to_csv(index=False).encode("utf-8"),
                       file_name="cleaned_data.csv", mime="text/csv")
    st.markdown("#### Analysis report")
    st.caption("Creates a PDF report (summary, insights, statistics, charts) and an Excel workbook.")
    signature = (name, sheet, accent_name, int(pd.util.hash_pandas_object(dff, index=True).sum()))
    if st.button("Generate PDF and Excel report"):
        with st.spinner("Building report..."):
            st.session_state["report_files"] = {
                "pdf": build_pdf(dff, ins, info, clean_report, ACC),
                "xlsx": build_excel(dff, ins, clean_report), "sig": signature}
    files = st.session_state.get("report_files")
    if files and files["sig"] == signature:
        d1, d2 = st.columns(2)
        d1.download_button("Download PDF report", files["pdf"], file_name="analysis_report.pdf", mime="application/pdf")
        d2.download_button("Download Excel report", files["xlsx"], file_name="analysis_report.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.markdown("#### PowerPoint presentation")
    st.caption("Creates a ready-to-present deck with charts and speaker notes, like a data analyst would prepare for a meeting.")
    p1, p2 = st.columns(2)
    deck_title = p1.text_input("Presentation title", value="Data Analysis Report")
    presenter = p2.text_input("Presented by", value=user if user != "guest" else "Data Analyst")
    pptx_sig = signature + (deck_title, presenter)
    if st.button("Generate PowerPoint"):
        try:
            with st.spinner("Building presentation..."):
                st.session_state["pptx_file"] = {
                    "data": build_pptx(dff, ins, info, clean_report, ACC, deck_title or "Data Analysis Report",
                                       presenter or "Data Analyst", name), "sig": pptx_sig}
        except ImportError:
            st.error("The python-pptx library is not installed. Add 'python-pptx' to requirements.txt.")
    deck = st.session_state.get("pptx_file")
    if deck and deck["sig"] == pptx_sig:
        st.download_button("Download PowerPoint (.pptx)", deck["data"], file_name="data_analysis_presentation.pptx",
                           mime="application/vnd.openxmlformats-officedocument.presentationml.presentation")

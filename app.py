"""
World Cup 2026 Predictor — Streamlit dashboard.

Three tabs:
  1. Match Predictor    — live probabilities + SHAP waterfall for any 2026 matchup
  2. Tournament Sim     — 10,000-run Monte Carlo results with top-15 champion chart
  3. Methodology        — model comparison, SHAP importance, confusion matrix
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from src.data.ingestion import load_config
from src.models.explain import get_feature_names
from src.simulation.world_cup_simulator import _make_feature_row, load_team_states

# ─── Paths ────────────────────────────────────────────────────────────────────
# All paths anchored to app.py so they resolve correctly on Streamlit Cloud.

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="World Cup 2026 Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Cached loaders ───────────────────────────────────────────────────────────


@st.cache_resource
def _model():
    with open(MODELS_DIR / "best_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def _explainer():
    with open(MODELS_DIR / "shap_explainer.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def _config():
    # Pass the path explicitly so load_config doesn't have to walk up from src/
    return load_config(ROOT / "config" / "config.yaml")


@st.cache_data
def _team_states():
    # Resolve directly from DATA_DIR — no config-driven path construction.
    elo_df = pd.read_csv(DATA_DIR / "elo_ratings_wc2026.csv", parse_dates=["snapshot_date"])
    return load_team_states(elo_df, _config())


@st.cache_data
def _sim_results():
    return pd.read_csv(REPORTS_DIR / "tournament_probabilities.csv")


@st.cache_data
def _model_comparison():
    p = REPORTS_DIR / "model_comparison.csv"
    return pd.read_csv(p) if p.exists() else None


# ─── Helpers ──────────────────────────────────────────────────────────────────

_FRIENDLY = {
    "XGBStringClassifier": "XGBoost",
    "LogisticRegression": "Logistic Regression",
    "RandomForestClassifier": "Random Forest",
}

_OUTCOME_COLORS = {
    "H": "#1565C0",  # deep blue  – home win
    "D": "#90A4AE",  # gray       – draw
    "A": "#B71C1C",  # deep red   – away win
}


def _model_friendly_name() -> str:
    clf = _model().named_steps["classifier"]
    return _FRIENDLY.get(type(clf).__name__, type(clf).__name__)


def _predict(home: str, away: str) -> tuple[np.ndarray, list[str]]:
    """Return (probability_array, class_list) for a home/away matchup."""
    row = _make_feature_row(home, away, _team_states())
    X = pd.DataFrame([row])
    pipeline = _model()
    return pipeline.predict_proba(X)[0], list(pipeline.classes_)


def _shap_for_class(home: str, away: str, class_idx: int) -> shap.Explanation:
    """Return a single-sample SHAP Explanation slice for the given class index."""
    pipeline = _model()
    row = _make_feature_row(home, away, _team_states())
    X = pd.DataFrame([row])
    preprocessor = pipeline.named_steps["preprocessor"]
    names = get_feature_names(pipeline)
    X_t = pd.DataFrame(preprocessor.transform(X), columns=names)
    sv = _explainer()(X_t)          # shape (1, n_features, n_classes)
    return sv[0, :, class_idx]      # shape (n_features,)


def _prob_bar(labels: list[str], values: list[float]) -> go.Figure:
    colors = [_OUTCOME_COLORS.get(lbl.split()[0], "#78909C") for lbl in labels]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 105], title="Probability (%)"),
        height=180,
        margin=dict(l=160, r=60, t=20, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


# ─── Team list ────────────────────────────────────────────────────────────────

_TEAMS = sorted(t for g in _config()["simulation"]["groups"].values() for t in g)

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("World Cup 2026 Predictor")
    st.markdown("**Aseel Alomiri**")
    st.markdown("[GitHub &nearr;](https://github.com/a99el)", unsafe_allow_html=True)
    st.divider()
    st.caption(
        "Machine learning pipeline trained on 49,390 international "
        "matches (1872–2026). Features: Elo ratings, win rates, goal "
        "difference, confederation strength."
    )
    st.caption(f"Best model: **{_model_friendly_name()}**")

# ─── Tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(
    ["Match Predictor", "Tournament Simulation", "Methodology & Model"]
)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MATCH PREDICTOR
# ═══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.header("Match Predictor")
    st.caption("Select two of the 48 qualified 2026 World Cup teams and predict the match outcome.")

    col_h, col_vs, col_a = st.columns([5, 1, 5])
    with col_h:
        home = st.selectbox("Home Team", _TEAMS, index=_TEAMS.index("Argentina"))
    with col_vs:
        st.markdown("<div style='margin-top:28px;text-align:center;color:gray'>vs</div>",
                    unsafe_allow_html=True)
    with col_a:
        default_away = "France" if "France" != home else "Brazil"
        away = st.selectbox("Away Team", _TEAMS, index=_TEAMS.index(default_away))

    # Warn on same team
    if home == away:
        st.warning("Please select two different teams.")
        st.stop()

    # Session state: clear stale result when matchup changes
    _key = f"{home}|{away}"
    if st.session_state.get("_matchup") != _key:
        st.session_state.pop("_result", None)
        st.session_state["_matchup"] = _key

    btn_col, _ = st.columns([2, 8])
    if btn_col.button("Predict", type="primary", use_container_width=True):
        with st.spinner("Running prediction…"):
            proba, classes = _predict(home, away)
            st.session_state["_result"] = (proba, classes)

    if "_result" not in st.session_state:
        st.info("Select two teams above and click **Predict** to see the result.")
        st.stop()

    proba, classes = st.session_state["_result"]
    c2i = {c: i for i, c in enumerate(classes)}
    p_h = proba[c2i["H"]] * 100
    p_d = proba[c2i["D"]] * 100
    p_a = proba[c2i["A"]] * 100

    # ── Probability cards ─────────────────────────────────────────────────────
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{home} Win", f"{p_h:.1f}%")
    m2.metric("Draw", f"{p_d:.1f}%")
    m3.metric(f"{away} Win", f"{p_a:.1f}%")

    # ── Probability bar chart ─────────────────────────────────────────────────
    outcome_labels = [f"H  {home} Win", "D  Draw", f"A  {away} Win"]
    st.plotly_chart(
        _prob_bar(outcome_labels, [p_h, p_d, p_a]),
    )

    # ── SHAP waterfall ────────────────────────────────────────────────────────
    st.divider()

    pred_idx = int(np.argmax(proba))
    pred_class = classes[pred_idx]
    outcome_name = {"H": f"{home} Win", "D": "Draw", "A": f"{away} Win"}[pred_class]

    st.subheader("Feature contributions")
    st.caption(
        f"SHAP waterfall for the predicted outcome: **{outcome_name}** "
        f"({proba[pred_idx]*100:.1f}%). Each bar shows how much a feature "
        "pushes the model toward or away from this outcome."
    )

    with st.spinner("Computing SHAP values…"):
        sv = _shap_for_class(home, away, pred_idx)

    plt.close("all")
    shap.plots.waterfall(sv, max_display=13, show=False)
    wf_fig = plt.gcf()
    wf_fig.set_size_inches(9, 5)
    st.pyplot(wf_fig)
    plt.close("all")

    st.caption(
        f"Powered by {_model_friendly_name()} "
        "trained on 49,390 international matches since 1872."
    )

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — TOURNAMENT SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.header("Tournament Simulation")

    sim = _sim_results()

    st.markdown(
        "**10,000 simulations of the 2026 World Cup** — each run samples match "
        "outcomes from the model's predicted probabilities and plays through all "
        "72 group-stage matches plus knockout rounds."
    )
    st.divider()

    # ── Top-15 champion probability chart ─────────────────────────────────────
    top15 = sim.head(15).sort_values("champion_pct", ascending=True)
    fig_top = go.Figure(
        go.Bar(
            x=top15["champion_pct"],
            y=top15["team"],
            orientation="h",
            text=top15["champion_pct"].map(lambda x: f"{x:.1f}%"),
            textposition="outside",
            cliponaxis=False,
            marker=dict(
                color=top15["champion_pct"],
                colorscale="Blues",
                showscale=False,
            ),
        )
    )
    fig_top.update_layout(
        title="Champion Probability — Top 15",
        xaxis=dict(title="Champion probability (%)", range=[0, max(top15["champion_pct"]) * 1.25]),
        height=480,
        margin=dict(l=150, r=80, t=60, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_top)

    # ── Saudi Arabia spotlight ─────────────────────────────────────────────────
    st.divider()
    saudi = sim[sim["team"] == "Saudi Arabia"]
    if not saudi.empty:
        r = saudi.iloc[0]
        st.subheader("Saudi Arabia — Simulation Spotlight")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Champion", f"{r['champion_pct']:.2f}%")
        s2.metric("Final", f"{r['final_pct']:.2f}%")
        s3.metric("Semi-Final", f"{r['semi_final_pct']:.2f}%")
        s4.metric("Quarter-Final", f"{r['quarter_final_pct']:.2f}%")
        s5.metric("Round of 32", f"{r['round_of_32_pct']:.1f}%")
        st.divider()

    # ── Full sortable/searchable table ────────────────────────────────────────
    st.subheader("Full Results — All 48 Teams")

    # Saudi Arabia row first, rest sorted by champion probability
    saudi_rows = sim[sim["team"] == "Saudi Arabia"]
    other_rows = sim[sim["team"] != "Saudi Arabia"]
    display_df = pd.concat([saudi_rows, other_rows]).reset_index(drop=True)

    pct_cols = [c for c in display_df.columns if c != "team"]

    def _highlight_saudi(row: pd.Series) -> list[str]:
        bg = "background-color: #fff9e6"
        return [bg] * len(row) if row["team"] == "Saudi Arabia" else [""] * len(row)

    styled = (
        display_df.style
        .apply(_highlight_saudi, axis=1)
        .format({c: "{:.1f}%" for c in pct_cols})
    )
    st.dataframe(styled, height=520)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — METHODOLOGY & MODEL
# ═══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.header("Methodology & Model")

    col_text, col_table = st.columns([3, 2])

    with col_text:
        st.subheader("Data")
        st.markdown(
            """
**Match results** — 49,390 international matches from 1872 to 2026 sourced from
[martj42/international_results](https://github.com/martj42/international_results).

**Elo ratings** — Year-end point-in-time snapshots for all 48 qualified 2026 WC
teams.  Every snapshot captures rating, rank, win/loss/draw record, goal counts,
confederation, and host flag.  Only snapshots dated *before* a match's date are
used — no leakage.
            """
        )

        st.subheader("Features (13 numeric + 2 categorical)")
        st.markdown(
            """
| Feature | Description |
|---|---|
| `elo_diff` | Home Elo minus away Elo |
| `home/away_rating` | Absolute Elo rating |
| `home/away_rank` | World rank at snapshot |
| `home/away_win_rate` | Wins ÷ matches played |
| `home/away_goal_diff_per_match` | Normalised goal difference |
| `home/away_confederation_strength` | Mean Elo of confederation |
| `home/away_is_host` | Tournament host flag |
| `home/away_confederation` | One-hot encoded confederation |
            """
        )

        st.subheader("Training")
        st.markdown(
            """
**Temporal split at 2018** — all pre-2018 matches for training, 2018-2026 for
testing.  No random split; simulates real deployment on unseen future matches.

**Best model selection** by **log loss** — rewards well-calibrated probabilities.
A model that says "70% home win" should be right ~70% of the time.  Log loss
penalises confident wrong predictions more than accuracy does, which matters for
the downstream Monte Carlo simulation.
            """
        )

    with col_table:
        st.subheader("Model Comparison")
        comp = _model_comparison()
        if comp is not None:
            best_idx = int(comp["log_loss"].astype(float).idxmin())

            def _hl_best(row: pd.Series) -> list[str]:
                return (
                    ["background-color: #e8f5e9"] * len(row)
                    if row.name == best_idx
                    else [""] * len(row)
                )

            display_comp = comp.copy()
            display_comp.columns = ["Model", "Accuracy", "F1 (weighted)", "Log Loss"]
            for col in ["Accuracy", "F1 (weighted)", "Log Loss"]:
                display_comp[col] = display_comp[col].map(lambda x: f"{float(x):.4f}")

            st.dataframe(
                display_comp.style.apply(_hl_best, axis=1),
                hide_index=True,
            )
            st.caption("Green row = best model (lowest log loss).")
        else:
            st.info("Run `python -m src.models.evaluate` to generate model_comparison.csv.")

    st.divider()

    col_shap, col_cm = st.columns(2)

    with col_shap:
        st.subheader("Global Feature Importance")
        st.caption(
            "Mean |SHAP| across 1,000 test-set matches — how much each feature "
            "shifts the predicted Home Win probability on average."
        )
        bar_path = REPORTS_DIR / "shap_bar.png"
        if bar_path.exists():
            st.image(str(bar_path))
        else:
            st.info("Run `python -m src.models.explain` to generate SHAP plots.")

    with col_cm:
        st.subheader("Best Model — Confusion Matrix")
        clf_name = type(_model().named_steps["classifier"]).__name__
        cm_path = REPORTS_DIR / f"confusion_matrix_{clf_name.lower().replace(' ', '_')}.png"
        if not cm_path.exists():
            # Fallback: first available confusion matrix
            candidates = sorted(REPORTS_DIR.glob("confusion_matrix_*.png"))
            cm_path = candidates[0] if candidates else None
        if cm_path and cm_path.exists():
            st.image(str(cm_path))
        else:
            st.info("Run `python -m src.models.evaluate` to generate confusion matrices.")

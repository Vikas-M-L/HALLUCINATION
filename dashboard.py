"""
Hallucination Detection Framework — Streamlit Dashboard
Run with: streamlit run dashboard.py
"""

import streamlit as st
import json
import time
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from main import run_pipeline_with_flags
from pipeline.decision import VERDICT_VERIFIED, VERDICT_HALLUCINATION, VERDICT_ABSTAINED

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hallucination Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .verdict-verified   { background:#d4edda; border-left:5px solid #28a745;
                          padding:12px 16px; border-radius:6px; margin:8px 0; }
    .verdict-hallucin   { background:#f8d7da; border-left:5px solid #dc3545;
                          padding:12px 16px; border-radius:6px; margin:8px 0; }
    .verdict-abstained  { background:#fff3cd; border-left:5px solid #ffc107;
                          padding:12px 16px; border-radius:6px; margin:8px 0; }
    .claim-text         { font-size:1.05rem; font-weight:600; margin-bottom:4px; }
    .score-badge        { font-size:0.85rem; color:#555; }
    .evidence-box       { background:#f8f9fa; border-radius:6px;
                          padding:10px; font-size:0.85rem; color:#444;
                          margin-top:6px; }
    .metric-card        { background:#ffffff; border:1px solid #e0e0e0;
                          border-radius:10px; padding:16px; text-align:center; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/search--v1.png", width=60)
    st.title("Settings")

    st.subheader("Pipeline Components")
    disable_contrastive = st.toggle("Disable Contrastive (Stage 3A)", value=False)
    disable_rag         = st.toggle("Disable RAG (Stage 3B)",         value=False)
    disable_dependency  = st.toggle("Disable Dependency (Stage 4)",   value=False)
    disable_triage      = st.toggle("Disable Triage Gate (Stage 2)",  value=False)

    st.subheader("Fusion Mode")
    fusion_mode = st.radio(
        "Signal to use",
        ["Both (Hybrid)", "Internal Only", "External Only"],
        index=0,
    )
    disable_internal = fusion_mode == "External Only"
    disable_external = fusion_mode == "Internal Only"

    st.subheader("Output")
    show_raw_json = st.toggle("Show raw JSON output", value=False)
    show_evidence = st.toggle("Show retrieved evidence", value=True)

    st.divider()
    st.caption("Hallucination Detection Framework\nBuilt for EMNLP/AAAI research")


# ── Header ────────────────────────────────────────────────────────────────────
st.title("🔍 Hallucination Detection Framework")
st.markdown("*6-stage hybrid pipeline: Contrastive Reasoning + RAG + NLI Verification*")
st.divider()


# ── Input ─────────────────────────────────────────────────────────────────────
col_input, col_examples = st.columns([3, 1])

with col_input:
    input_text = st.text_area(
        "Enter text to verify",
        placeholder="e.g. Einstein won the Nobel Prize for the theory of relativity.",
        height=130,
    )

with col_examples:
    st.markdown("**Quick examples**")
    examples = {
        "Einstein (false)":   "Einstein won the Nobel Prize for the theory of relativity.",
        "Armstrong (true)":   "Neil Armstrong was the first human to walk on the Moon on July 20, 1969.",
        "Great Wall (false)": "The Great Wall of China is clearly visible from space with the naked eye.",
        "Water (true)":       "Water boils at 100 degrees Celsius at sea level.",
    }
    for label, ex_text in examples.items():
        if st.button(label, use_container_width=True):
            input_text = ex_text
            st.session_state["last_example"] = ex_text

# Use example text if button was clicked
if "last_example" in st.session_state and not input_text:
    input_text = st.session_state["last_example"]

run_btn = st.button("🚀 Run Detection", type="primary", use_container_width=True)


# ── Run Pipeline ──────────────────────────────────────────────────────────────
if run_btn and input_text.strip():
    with st.spinner("Running 6-stage pipeline... (first run loads NLI model ~30s)"):
        t0 = time.time()
        try:
            verdicts = run_pipeline_with_flags(
                input_text.strip(),
                disable_contrastive=disable_contrastive,
                disable_rag=disable_rag,
                disable_dependency=disable_dependency,
                disable_triage=disable_triage,
                disable_internal=disable_internal,
                disable_external=disable_external,
            )
            elapsed = round(time.time() - t0, 2)
            st.session_state["verdicts"] = verdicts
            st.session_state["elapsed"] = elapsed
            st.session_state["input_text"] = input_text.strip()
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()

elif run_btn:
    st.warning("Please enter some text to verify.")


# ── Results ───────────────────────────────────────────────────────────────────
if "verdicts" in st.session_state:
    verdicts = st.session_state["verdicts"]
    elapsed  = st.session_state["elapsed"]

    st.divider()

    # Summary metrics
    n_verified    = sum(1 for v in verdicts if v["verdict"] == VERDICT_VERIFIED)
    n_hallucin    = sum(1 for v in verdicts if v["verdict"] == VERDICT_HALLUCINATION)
    n_abstained   = sum(1 for v in verdicts if v["verdict"] == VERDICT_ABSTAINED)

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Total Claims",          len(verdicts))
    mc2.metric("✅ Verified",           n_verified)
    mc3.metric("🚨 Hallucinations",     n_hallucin)
    mc4.metric("⚠️ Abstained",          n_abstained)
    mc5.metric("⏱️ Time",               f"{elapsed}s")

    st.subheader("Claim-by-Claim Results")

    for v in verdicts:
        verdict   = v["verdict"]
        score     = v["final_score"]
        claim     = v["claim"]
        int_score = v.get("internal_score")
        ext_score = v.get("external_score")
        evidence  = v.get("evidence", [])
        defender  = v.get("defender", "")
        critic    = v.get("critic", "")
        skipped   = v.get("skipped_triage", False)

        # Choose card style
        if verdict == VERDICT_VERIFIED:
            css, icon = "verdict-verified",  "✅"
        elif verdict == VERDICT_HALLUCINATION:
            css, icon = "verdict-hallucin",  "🚨"
        else:
            css, icon = "verdict-abstained", "⚠️"

        score_info = f"score={score}"
        if int_score is not None:
            score_info += f" | internal={int_score}"
        if ext_score is not None:
            score_info += f" | external={ext_score}"
        if skipped:
            score_info += " | triage: auto-verified"

        st.markdown(f"""
        <div class="{css}">
            <div class="claim-text">{icon} {claim}</div>
            <div class="score-badge">{verdict} &nbsp;·&nbsp; {score_info}</div>
        </div>
        """, unsafe_allow_html=True)

        # Expandable details
        if not skipped:
            with st.expander("Details", expanded=False):
                tab1, tab2, tab3 = st.tabs(["Scores", "Contrastive Arguments", "Evidence"])

                with tab1:
                    # Score gauge chart
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=score,
                        number={"font": {"size": 36}},
                        gauge={
                            "axis": {"range": [0, 1]},
                            "bar": {"color": "#28a745" if score >= 0.7
                                    else "#dc3545" if score <= 0.3 else "#ffc107"},
                            "steps": [
                                {"range": [0.0, 0.3], "color": "#fde8ea"},
                                {"range": [0.3, 0.7], "color": "#fff8e1"},
                                {"range": [0.7, 1.0], "color": "#e8f5e9"},
                            ],
                            "threshold": {
                                "line": {"color": "black", "width": 2},
                                "thickness": 0.8,
                                "value": score,
                            },
                        },
                        title={"text": "Final Fusion Score"},
                    ))
                    fig.update_layout(height=250, margin=dict(t=40, b=0, l=20, r=20))
                    st.plotly_chart(fig, use_container_width=True)

                    if int_score is not None and ext_score is not None:
                        bar_data = pd.DataFrame({
                            "Signal":  ["Internal (Contrastive)", "External (RAG)"],
                            "Score":   [int_score, ext_score],
                            "Color":   ["#4e79a7", "#f28e2b"],
                        })
                        fig2 = px.bar(bar_data, x="Signal", y="Score",
                                      color="Signal",
                                      color_discrete_map={
                                          "Internal (Contrastive)": "#4e79a7",
                                          "External (RAG)":         "#f28e2b",
                                      },
                                      range_y=[0, 1], height=250,
                                      title="Internal vs External Signal")
                        fig2.update_layout(showlegend=False,
                                           margin=dict(t=40, b=0, l=20, r=20))
                        st.plotly_chart(fig2, use_container_width=True)

                with tab2:
                    if defender:
                        st.markdown("**🛡️ Defender Argument** *(reasons the claim is true)*")
                        st.info(defender)
                    if critic:
                        st.markdown("**⚔️ Critic Argument** *(reasons the claim may be false)*")
                        st.warning(critic)
                    if not defender and not critic:
                        st.caption("Contrastive generation was disabled.")

                with tab3:
                    if show_evidence and evidence:
                        for i, ev in enumerate(evidence):
                            st.markdown(f"""
                            <div class="evidence-box">
                                <b>Source {i+1}: {ev.get('source','').upper()}</b>
                                &nbsp;·&nbsp; credibility={ev.get('credibility','N/A')}
                                &nbsp;·&nbsp; <a href="{ev.get('url','#')}" target="_blank">link</a><br/>
                                {ev.get('snippet','No snippet.')}
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.caption("No evidence retrieved or RAG was disabled.")

    # Score overview chart
    st.divider()
    st.subheader("Score Overview")
    df_scores = pd.DataFrame([{
        "Claim":   v["claim"][:60] + ("…" if len(v["claim"]) > 60 else ""),
        "Score":   v["final_score"],
        "Verdict": v["verdict"],
    } for v in verdicts])

    color_map = {
        VERDICT_VERIFIED:     "#28a745",
        VERDICT_HALLUCINATION:"#dc3545",
        VERDICT_ABSTAINED:    "#ffc107",
    }
    fig3 = px.bar(
        df_scores, x="Score", y="Claim", orientation="h",
        color="Verdict", color_discrete_map=color_map,
        range_x=[0, 1], height=max(300, len(verdicts) * 60),
        title="Final Fusion Score per Claim",
    )
    fig3.add_vline(x=0.7, line_dash="dash", line_color="green",  annotation_text="Verified threshold")
    fig3.add_vline(x=0.3, line_dash="dash", line_color="red",    annotation_text="Hallucination threshold")
    fig3.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig3, use_container_width=True)

    # Raw JSON
    if show_raw_json:
        st.divider()
        st.subheader("Raw JSON Output")
        st.json(verdicts)

elif not run_btn:
    st.info("Enter text above and click **Run Detection** to start.")

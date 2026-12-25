"""Phase 8: HeatNet dashboard (Streamlit + Plotly).

    streamlit run src/app/dashboard.py

Four tabs, all **read-only over artifacts produced by earlier phases** —
the dashboard itself runs no CFD and no training:

1. **Design Explorer**   — LHS screening pool: parameter space, predicted
   peak temperature, heat removal, top-K highlights.
2. **Prediction vs CFD** — benchmark summary + per-case error distributions
   for HeatNet and the POD/U-Net/FNO baselines on the identical test split.
3. **Physics QA**        — environment check, mesh generation/independence,
   CFD batch QA pass rates.
4. **Screening Results** — Pareto-selected top designs and their optional
   CFD verification deltas.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
ART = REPO_ROOT / "artifacts"

st.set_page_config(page_title="HeatNet", page_icon="🔥", layout="wide")


# --------------------------------------------------------------------------------------
# loaders (cached; tolerate missing phases)
# --------------------------------------------------------------------------------------
@st.cache_data
def load_json(rel: str):
    p = ART / rel
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


@st.cache_data
def load_csv(rel: str):
    p = ART / rel
    if not p.is_file():
        return None
    try:
        return pd.read_csv(p)
    except (pd.errors.ParserError, OSError):
        return None


def phase_notice(phase: str, artifact: str) -> None:
    st.info(f"**{phase}** has not produced `{artifact}` yet — "
            f"run the corresponding phase script first.")


# --------------------------------------------------------------------------------------
# Tab 1 — Design Explorer
# --------------------------------------------------------------------------------------
def tab_design_explorer() -> None:
    st.header("Design Explorer")
    df = load_csv("screening/candidates.csv")
    if df is None:
        phase_notice("Phase 7 (screening)", "artifacts/screening/candidates.csv")
        st.code("python scripts/screen_designs.py --n-candidates 500 --top-k 5")
        return

    st.caption(f"{len(df)} LHS candidates · seeded from configs/default.yaml")
    c1, c2, c3 = st.columns(3)
    c1.metric("candidates", len(df))
    c2.metric("predicted T_max range",
              f"{df.t_max_pred_k.min():.1f} – {df.t_max_pred_k.max():.1f} K")
    c3.metric("heat removal range",
              f"{df.heat_removal_w.min():.2f} – {df.heat_removal_w.max():.2f} W")

    heat_max = float(df.t_max_pred_k.max() or 1)
    fig = px.scatter_3d(
        df, x="fin_height_mm", y="fin_spacing_mm", z="n_fins",
        color="t_max_pred_k", color_continuous_scale="Inferno",
        size="heat_removal_w", hover_data=["case_id", "fin_thickness_mm",
                                           "inlet_velocity_mps", "heat_flux_w_m2"],
        title="Predicted peak temperature over the design space",
        range_color=[float(df.t_max_pred_k.min()), heat_max])
    fig.update_layout(height=520)
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        fig2 = px.scatter(df, x="heat_removal_w", y="t_max_pred_k",
                          color="inlet_velocity_mps", hover_data=["case_id"],
                          title="Heat removal vs predicted peak temperature",
                          labels={"t_max_pred_k": "predicted T_max [K]",
                                  "heat_removal_w": "heat removal [W]"})
        st.plotly_chart(fig2, use_container_width=True)
    with right:
        fig3 = px.parallel_coordinates(
            df, dimensions=["fin_height_mm", "fin_thickness_mm", "fin_spacing_mm",
                            "n_fins", "inlet_velocity_mps", "heat_flux_w_m2",
                            "t_max_pred_k"],
            color="t_max_pred_k", color_continuous_scale="Inferno",
            title="Parameter space coloured by predicted T_max")
        st.plotly_chart(fig3, use_container_width=True)

    selected = st.multiselect("case_id", df.case_id.tolist(),
                              default=df.case_id.tolist()[:5])
    if selected:
        st.dataframe(df[df.case_id.isin(selected)], use_container_width=True)


# --------------------------------------------------------------------------------------
# Tab 2 — Prediction vs CFD
# --------------------------------------------------------------------------------------
def tab_prediction_vs_cfd() -> None:
    st.header("Prediction vs CFD")
    bench = load_csv("reports/benchmark_summary.csv")
    if bench is None:
        phase_notice("Phase 6 (evaluation)", "artifacts/reports/benchmark_summary.csv")
        st.code("python scripts/evaluate.py")
        return

    targets = load_json("reports/env_check.json")  # placeholder for config echo
    st.subheader("Benchmark (identical held-out test split)")
    st.dataframe(bench, use_container_width=True)

    fig = go.Figure()
    fig.add_bar(name="rel L2", x=bench.model, y=bench.rel_l2_mean)
    fig.add_hline(y=0.05, line_dash="dot", annotation_text="target ≤ 5%")
    fig.update_layout(title="Mean relative L2 error", yaxis_title="rel L2")
    st.plotly_chart(fig, use_container_width=True)

    per_case = load_csv("reports/per_case_results.csv")
    if per_case is not None:
        left, right = st.columns(2)
        with left:
            fig2 = px.box(per_case, x="model", y="peak_mae_k",
                          title="Per-case peak temperature MAE [K]")
            st.plotly_chart(fig2, use_container_width=True)
        with right:
            fig3 = px.box(per_case, x="model", y="rel_l2",
                          title="Per-case relative L2 error")
            st.plotly_chart(fig3, use_container_width=True)
        st.dataframe(per_case.pivot_table(index="case_id", columns="model",
                                          values="rel_l2").round(4),
                     use_container_width=True)
    else:
        phase_notice("Phase 6 (evaluation)", "artifacts/reports/per_case_results.csv")
    _ = targets


# --------------------------------------------------------------------------------------
# Tab 3 — Physics QA
# --------------------------------------------------------------------------------------
def _status_card(label: str, payload: dict | None, pass_keys: tuple[str, ...]) -> None:
    if payload is None:
        st.warning(f"{label}: not available")
        return
    ok = all(bool(payload.get(k)) for k in pass_keys if k in payload)
    if not ok and "all_passed" in payload:
        ok = bool(payload["all_passed"])
    st.success(f"{label}: PASS") if ok else st.error(f"{label}: CHECK FAILED")


def tab_physics_qa() -> None:
    st.header("Physics QA")

    env = load_json("reports/env_check.json")
    mesh = load_json("reports/mesh_generation_summary.json")
    indep = load_json("reports/mesh_independence.json")
    cfd = load_json("reports/cfd_batch_summary.json")

    cols = st.columns(4)
    with cols[0]:
        _status_card("Environment", env, ("all_passed",))
    with cols[1]:
        _status_card("Mesh generation", mesh, ("all_passed",))
    with cols[2]:
        _status_card("Mesh independence", indep, ("all_passed",))
    with cols[3]:
        _status_card("CFD batch", cfd, ("all_passed",))

    if mesh:
        st.subheader("Mesh generation")
        rows = mesh.get("cases") or mesh.get("items") or []
        if rows and isinstance(rows, list) and isinstance(rows[0], dict):
            df = pd.DataFrame(rows)
            if "mesh_cells" in df.columns:
                st.bar_chart(df.set_index("case_id")["mesh_cells"])
        else:
            st.json(mesh)

    if indep:
        st.subheader("Mesh independence")
        st.json(indep)

    # per-case CFD QA pass rate straight from the case folders
    raw = ART / "dataset" / "raw_openfoam"
    qa_files = sorted(raw.glob("hn-*/cfd_qa.json"))
    if qa_files:
        oks, its, resid, ebal = [], [], [], []
        for p in qa_files:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            oks.append(bool(d.get("ok")))
            its.append(d.get("iterations"))
            resid.append(d.get("max_final_residual"))
            ebal.append(d.get("energy_balance_error"))
        n = len(oks)
        st.subheader(f"CFD QA — {n} solved cases")
        c1, c2, c3 = st.columns(3)
        c1.metric("QA pass rate", f"{sum(oks) / max(n, 1):.1%}",
                  f"{sum(oks)}/{n}")
        if any(x is not None for x in its):
            c2.metric("median iterations", int(pd.Series(its).median()))
        if any(x is not None for x in ebal):
            c3.metric("max energy balance err",
                      f"{max(x for x in ebal if x is not None):.3%}")
        fig = px.histogram(x=[r for r in resid if r is not None],
                           nbins=40, title="Final residual distribution (log scale)")
        fig.update_xaxes(type="log")
        st.plotly_chart(fig, use_container_width=True)
    else:
        phase_notice("Phase 3 (CFD batch)", "artifacts/dataset/raw_openfoam/hn-*/cfd_qa.json")


# --------------------------------------------------------------------------------------
# Tab 4 — Screening Results
# --------------------------------------------------------------------------------------
def tab_screening_results() -> None:
    st.header("Screening Results")
    summary = load_json("reports/screening_summary.json")
    if summary is None:
        phase_notice("Phase 7 (screening)", "artifacts/reports/screening_summary.json")
        st.code("python scripts/screen_designs.py --n-candidates 500 --top-k 5")
        return

    st.caption(f"selection policy: {summary.get('selection_policy', '')}")
    c1, c2, c3 = st.columns(3)
    c1.metric("candidates succeeded",
              f"{summary.get('n_succeeded', '?')}/{summary.get('n_candidates', '?')}")
    c2.metric("top-k", summary.get("top_k", "?"))
    c3.metric("failures", summary.get("n_failed", 0))

    top = pd.DataFrame(summary.get("top", []))
    if not top.empty:
        st.subheader("Top-K designs (Pareto)")
        st.dataframe(top, use_container_width=True)
        fig = px.bar(top, x="case_id", y="t_max_pred_k",
                     title="Predicted peak temperature of the selected designs")
        st.plotly_chart(fig, use_container_width=True)

    verified = load_csv("reports/top_designs_verified.csv")
    if verified is not None and not verified.empty:
        st.subheader("CFD verification of the top-K")
        st.dataframe(verified, use_container_width=True)
        fig = go.Figure()
        fig.add_bar(name="surrogate", x=verified.case_id, y=verified.surrogate_t_max_k)
        fig.add_bar(name="CFD", x=verified.case_id, y=verified.cfd_t_max_k)
        fig.update_layout(barmode="group", title="Surrogate vs CFD peak temperature [K]")
        st.plotly_chart(fig, use_container_width=True)
        if "abs_delta_k" in verified.columns:
            st.metric("max |surrogate − CFD| peak delta",
                      f"{verified.abs_delta_k.max():.2f} K")
    else:
        st.caption("No CFD verification yet — rerun with `--verify-cfd`.")


# --------------------------------------------------------------------------------------
tabs = st.tabs(["Design Explorer", "Prediction vs CFD", "Physics QA", "Screening Results"])
with tabs[0]:
    tab_design_explorer()
with tabs[1]:
    tab_prediction_vs_cfd()
with tabs[2]:
    tab_physics_qa()
with tabs[3]:
    tab_screening_results()

st.sidebar.markdown("**HeatNet** — physics-informed graph neural operator "
                    "for 2D conjugate heat transfer")
st.sidebar.caption(f"artifacts: `{ART}`")

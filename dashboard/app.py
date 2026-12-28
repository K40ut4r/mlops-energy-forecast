"""Smart Energy Forecast dashboard for energy and facility managers.

Run with ``streamlit run dashboard/app.py``. It uses the REST API at ``$API_URL``
(default http://localhost:8000) and falls back to local inference when the API
is not running. The assistant needs a local Ollama server (``$OLLAMA_URL``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from energy_forecast.assistant.facts import BRIEFING, build_facts, messages_for  # noqa: E402
from energy_forecast.assistant.ollama import AssistantUnavailable, OllamaClient  # noqa: E402
from energy_forecast.config import load_params  # noqa: E402
from energy_forecast.dashboard_backend import Backend  # noqa: E402

st.set_page_config(page_title="Smart Energy Forecast", page_icon="⚡", layout="wide")

TEXT = {
    "en": {
        "subtitle": (
            "Grid electricity import of the whole facility (meter mi_a), "
            "forecast every 15 minutes."
        ),
        "as_of": "Forecast made at (UTC)",
        "as_of_help": (
            "The dataset ends on 31 Dec 2025: pick any moment to replay the forecast made then."
        ),
        "next_hour": "Next hour",
        "next_day": "Next 24 hours",
        "peak": "Expected peak",
        "vs_week": "vs last week",
        "error": "Model error (test MAE)",
        "tabs": ["Forecast", "Models", "Data quality", "Monitoring", "Assistant"],
        "actual": "Actual",
        "actual_after": "What really happened",
        "d1": "Day-ahead forecast",
        "h1": "Next-hour forecast",
        "replay_error": "This forecast vs what really happened: MAE {mae:.1f} kWh per 15 min.",
        "brief": "Write today's briefing",
        "ask": "Ask about the forecast",
        "facts": "What the assistant knows (computed, not generated)",
        "no_llm": "The assistant needs Ollama: install it, then run `ollama pull qwen3.5:4b`.",
        "retrain": "Retraining recommended",
        "ok": "No drift or accuracy alert",
        "alert": "Alert",
        "retrain_short": "retrain advised",
        "ok_short": "no alert",
    },
    "fr": {
        "subtitle": (
            "Électricité importée du réseau par toute l'usine (compteur mi_a), "
            "prévue par pas de 15 minutes."
        ),
        "as_of": "Prévision faite le (UTC)",
        "as_of_help": (
            "Les données s'arrêtent au 31/12/2025 : choisissez un instant pour rejouer "
            "la prévision faite à ce moment."
        ),
        "next_hour": "Prochaine heure",
        "next_day": "Prochaines 24 h",
        "peak": "Pic prévu",
        "vs_week": "vs sem. passée",
        "error": "Erreur du modèle (MAE test)",
        "tabs": ["Prévision", "Modèles", "Qualité des données", "Monitoring", "Assistant"],
        "actual": "Réel",
        "actual_after": "Ce qui s'est réellement passé",
        "d1": "Prévision J+1",
        "h1": "Prévision prochaine heure",
        "replay_error": "Cette prévision vs la réalité : MAE {mae:.1f} kWh par 15 min.",
        "brief": "Rédiger le briefing du jour",
        "ask": "Posez une question sur la prévision",
        "facts": "Ce que sait l'assistant (calculé, pas généré)",
        "no_llm": (
            "L'assistant a besoin d'Ollama : installez-le puis lancez `ollama pull qwen3.5:4b`."
        ),
        "retrain": "Réentraînement recommandé",
        "ok": "Aucune alerte de dérive ou de précision",
        "alert": "Alerte",
        "retrain_short": "réentraîner",
        "ok_short": "aucune alerte",
    },
}


@st.cache_resource(show_spinner=False)
def get_backend() -> Backend:
    params = load_params(os.environ.get("ENERGY_PARAMS") or ROOT / "params.yaml")
    return Backend(
        params, os.environ.get("API_URL", "http://localhost:8000"), os.environ.get("API_KEY")
    )


@st.cache_data(show_spinner=False, max_entries=64)
def get_forecast(horizon: str, as_of: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    return get_backend().forecast(horizon, as_of)


backend = get_backend()
p = backend.p
series = backend.series()

with st.sidebar:
    lang = st.radio("Language / Langue", ["en", "fr"], horizontal=True, format_func=str.upper)
    t = TEXT[lang]
    first = series.index.min() + pd.Timedelta(days=15)
    last = series.index.max()
    default = pd.Timestamp("2025-12-12 07:45")
    day = st.date_input(
        t["as_of"],
        default.date(),
        min_value=first.date(),
        max_value=last.date(),
        help=t["as_of_help"],
    )
    hour = st.select_slider(
        "UTC",
        options=[f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)],
        value="07:45",
    )
    as_of = pd.Timestamp(f"{day} {hour}")
    st.divider()
    st.caption(
        f"Backend: **{backend.mode}**"
        + (" (REST API)" if backend.mode == "api" else " (local inference, API not running)")
    )

st.title("⚡ Smart Energy Forecast")
st.caption(t["subtitle"])

d1, d1_meta = get_forecast("d1", as_of)
h1, h1_meta = get_forecast("h1", as_of)
metrics_d1 = backend.report("metrics", "d1.json") or {}
monitoring = backend.report("monitoring", "retrain_decision.json")

total = float(d1["kwh"].sum())
peak = d1.loc[d1["kw_avg"].idxmax()]
week = series[
    (series.index >= d1["time"].iloc[0] - pd.Timedelta("7D"))
    & (series.index <= d1["time"].iloc[-1] - pd.Timedelta("7D"))
]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(t["next_hour"], f"{h1['kwh'].sum():,.0f} kWh")
c2.metric(
    t["next_day"],
    f"{total:,.0f} kWh",
    f"{(total / week.sum() - 1) * 100:+.1f}% {t['vs_week']}" if len(week) > 90 else None,
    delta_color="inverse",
)
c3.metric(
    t["peak"],
    f"{peak['kw_avg']:,.0f} kW",
    f"{peak['time']:%a %H:%M} UTC",
    delta_color="off",
    delta_arrow="off",
)
c4.metric(
    t["error"],
    f"{float(d1_meta.get('test_mae') or 0):.1f} kWh",
    f"{d1_meta.get('family')} v{d1_meta.get('version')}",
    delta_color="off",
    delta_arrow="off",
)
if monitoring:
    alert = bool(monitoring.get("retrain"))
    c5.metric(
        "Monitoring",
        t["alert"] if alert else "OK",
        t["retrain_short"] if alert else t["ok_short"],
        delta_color="inverse" if alert else "off",
        delta_arrow="off",
    )

tab_fc, tab_models, tab_data, tab_mon, tab_ai = st.tabs(t["tabs"])

with tab_fc:
    past = series[(series.index > as_of - pd.Timedelta("3D")) & (series.index <= as_of)]
    after = series[(series.index > as_of) & (series.index <= d1["time"].iloc[-1])]
    fig = go.Figure()
    fig.add_scatter(
        x=past.index, y=past.values * 4, name=t["actual"], line=dict(color="#8d99a6", width=1.5)
    )
    if len(after):
        fig.add_scatter(
            x=after.index,
            y=after.values * 4,
            name=t["actual_after"],
            line=dict(color="#8d99a6", width=1.2, dash="dot"),
        )
    fig.add_scatter(
        x=d1["time"], y=d1["kw_avg"], name=t["d1"], line=dict(color="#3b8bd0", width=2.5)
    )
    fig.add_scatter(
        x=h1["time"],
        y=h1["kw_avg"],
        name=t["h1"],
        mode="lines+markers",
        line=dict(color="#e07a1f", width=2.5),
    )
    fig.add_vline(x=as_of, line=dict(color="#bbb", dash="dash"))
    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=10, b=10),
        yaxis_title="kW (average per 15 min)",
        legend=dict(orientation="h", y=1.08),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)
    if len(after) >= 90:
        joined = d1.set_index("time")["kwh"].to_frame().join(after.rename("actual")).dropna()
        st.caption(
            t["replay_error"].format(mae=float((joined["kwh"] - joined["actual"]).abs().mean()))
        )

with tab_models:
    for name, label in (("d1", t["d1"]), ("h1", t["h1"])):
        table = backend.comparison(name)
        m = backend.report("metrics", f"{name}.json") or {}
        st.subheader(label)
        if table is None:
            st.info("Run `dvc repro` to train the models.")
            continue
        st.markdown(
            f"Deployed: **{m.get('registered')}** (version {m.get('production_version')}), "
            f"test MAE **{m.get('test_mae')}** vs persistence "
            f"{m.get('persistence_test_mae')} kWh per 15 min. Families are ranked by "
            "walk-forward validation MAE (1 Sep - 17 Oct), the registry gates use the "
            "promotion window (18 - 31 Oct), and the test columns (Nov - Dec) are reported "
            "only: no decision reads them."
        )
        cols = [
            "val_mae",
            "val_mae_worst_fold",
            "promo_mae",
            "test_mae",
            "test_rmse",
            "test_wape",
            "test_mase",
            "test_r2",
            "test_mae_regular_weeks",
            "latency_ms_96",
            "size_kb",
        ]
        st.dataframe(table[[c for c in cols if c in table]], use_container_width=True)
        img = p.root / "reports" / "figures" / f"{name}_forecast_vs_actual.png"
        if img.exists():
            st.image(str(img))

with tab_data:
    clean = backend.report("data", "clean_summary.json")
    if clean:
        a, b, c, d = st.columns(4)
        a.metric("Windows", f"{clean['windows']:,}")
        b.metric("Usable", f"{clean['usable_pct']}%")
        c.metric("Largest gap", f"{clean['largest_gap_windows'] * 15 / 60:.0f} h")
        d.metric("Documented meter faults", clean.get("fault_events", 0))
        st.write("Window status:", clean["status_counts"])
    rows = []
    for suite in ("raw", "clean", "features_h1", "features_d1"):
        r = backend.report("validation", f"{suite}.json")
        if r:
            rows.append(
                {
                    "suite": suite,
                    "passed": f"{r['successful']}/{r['evaluated']}",
                    "success": r["success"],
                    "rows": r["rows"],
                    "failed": ", ".join(r["failed"]) or "-",
                }
            )
    if rows:
        st.subheader("Great Expectations")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab_mon:
    if not monitoring:
        st.info("Run the monitor stage (`dvc repro monitor`).")
    else:
        (st.error if monitoring["retrain"] else st.success)(
            t["retrain"] if monitoring["retrain"] else t["ok"]
        )
        for reason in monitoring.get("reasons", []):
            st.write("•", reason)
        st.caption(
            f"Window {monitoring['current_window'][0]} → {monitoring['current_window'][1]}, "
            f"model v{monitoring.get('model_version')}"
        )
        img = p.root / "reports" / "monitoring" / "drift_timeline.png"
        if img.exists():
            st.image(str(img))
        html = p.root / "reports" / "monitoring" / "drift_report.html"
        if html.exists():
            with st.expander("Evidently report"):
                st.components.v1.html(html.read_text(encoding="utf-8"), height=900, scrolling=True)

with tab_ai:
    facts = build_facts(series, d1, h1, d1_meta, monitoring, metrics_d1.get("persistence_test_mae"))
    with st.expander(t["facts"]):
        st.markdown("\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1)))
    client = OllamaClient(
        os.environ.get("OLLAMA_URL", p.assistant.base_url),
        p.assistant.models,
        p.assistant.timeout_s,
    )
    try:
        model = client.pick_model()
        st.caption(f"Local model: **{model}** (Ollama). Numbers come from the facts above.")
    except AssistantUnavailable as exc:
        model = None
        st.warning(f"{t['no_llm']}\n\n{exc}")
    if model:
        key = f"chat-{lang}-{as_of}"
        history = st.session_state.setdefault(key, [])
        if st.button(t["brief"], type="primary"):
            history.append({"role": "user", "content": t["brief"]})
            with st.chat_message("assistant"):
                reply = st.write_stream(client.stream(messages_for(facts, BRIEFING, lang), model))
            history.append({"role": "assistant", "content": reply})
            st.rerun()
        for msg in history:
            st.chat_message(msg["role"]).write(msg["content"])
        if question := st.chat_input(t["ask"]):
            st.chat_message("user").write(question)
            with st.chat_message("assistant"):
                reply = st.write_stream(
                    client.stream(messages_for(facts, question, lang, history), model)
                )
            history += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply},
            ]

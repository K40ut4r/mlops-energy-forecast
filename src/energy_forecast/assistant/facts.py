"""Compute the facts the assistant may talk about, and the prompts that bind it to them.

Small language models are good at wording and bad at arithmetic, so every total,
percentage and peak is computed here. The model receives a plain list of facts
and is told to quote them as given.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

LANGUAGES = {"en": "English", "fr": "French"}

SYSTEM = """You are the energy analyst of a manufacturing plant. You explain grid
electricity forecasts to the energy and facility managers.

Rules:
- Use only the FACTS below. Copy numbers exactly as written; never compute new ones
  and never attach a number to a different fact.
- If the question cannot be answered from the FACTS, say so in one sentence.
- Forecasting only: do not give instructions to switch, control or schedule equipment,
  and do not estimate cost savings.
- Do not mention fact numbers or the word FACTS. Be brief and concrete.
- Reply in {language}.

FACTS
{facts}"""

BRIEFING = (
    "Write a briefing for the energy manager as 4 to 5 short bullet points: the next "
    "24 hours compared with recent days, the expected peak, how far the forecast can "
    "be trusted, and any monitoring alert. Each bullet restates one or two FACTS; keep "
    "their numbers unchanged and never combine numbers from different facts."
)


def _kwh(x: float) -> str:
    return f"{x:,.0f} kWh"


def _change(new: float, old: float) -> str:
    """'12.3% lower' / '4.0% higher' / 'about the same'."""
    if not old:
        return "not comparable"
    d = (new / old - 1) * 100
    if abs(d) < 1:
        return "about the same"
    return f"{abs(d):.1f}% {'higher' if d > 0 else 'lower'}"


def build_facts(
    series: pd.Series,
    day_ahead: pd.DataFrame,
    next_hour: pd.DataFrame | None,
    model: dict[str, Any],
    monitoring: dict[str, Any] | None = None,
    persistence_mae: float | None = None,
) -> list[str]:
    """Compute the facts for one moment, each as a complete sentence.

    Small models restate full sentences faithfully but mix up numbers when they
    have to relate several of them, so every comparison is already worded here.

    Args:
        series: Observed kWh per window up to ``as_of`` (later values are ignored).
        day_ahead: Day-ahead forecast (``time``, ``kwh``, ``kw_avg``), 96 windows.
        next_hour: Next-hour forecast, or ``None``.
        model: Metadata of the day-ahead model (family, version, test_mae).
        monitoring: Latest retraining decision, if any.
        persistence_mae: Test MAE of the persistence baseline, for context.

    Returns:
        Fact sentences, most important first.
    """
    as_of = day_ahead["time"].iloc[0] - pd.Timedelta("15min")
    s = series[series.index <= as_of]
    start, end = day_ahead["time"].iloc[0], day_ahead["time"].iloc[-1] + pd.Timedelta("15min")
    total = float(day_ahead["kwh"].sum())
    kw = day_ahead["kw_avg"].to_numpy()
    peak = day_ahead.iloc[int(kw.argmax())]
    low = day_ahead.iloc[int(kw.argmin())]
    last24 = s[s.index > as_of - pd.Timedelta("1D")]
    last_week = s[(s.index >= start - pd.Timedelta("7D")) & (s.index < end - pd.Timedelta("7D"))]

    facts = [
        f"The forecast was made on {as_of:%A %d %B %Y} at {as_of:%H:%M} UTC and covers "
        f"{start:%A %H:%M} to {end:%A %H:%M} UTC.",
        f"Forecast grid electricity import for the next 24 hours: {_kwh(total)}.",
        f"Expected peak: {peak['kw_avg']:,.0f} kW on average in the 15 minutes starting "
        f"{peak['time']:%A %H:%M} UTC.",
        f"Expected lowest load: {low['kw_avg']:,.0f} kW on average in the 15 minutes starting "
        f"{low['time']:%A %H:%M} UTC.",
    ]
    if len(last24) >= 90:
        facts.append(
            f"The last 24 hours used {_kwh(float(last24.sum()))}; the next 24 hours are "
            f"forecast {_change(total, float(last24.sum()))}."
        )
    if len(last_week) >= 90:
        facts.append(
            f"The same 24 hours one week earlier used {_kwh(float(last_week.sum()))}; the "
            f"forecast is {_change(total, float(last_week.sum()))} than that."
        )
    if next_hour is not None and len(next_hour):
        facts.append(f"Forecast import for the next hour: {_kwh(float(next_hour['kwh'].sum()))}.")
    weekend = int((day_ahead["time"].dt.dayofweek >= 5).sum())
    if weekend:
        facts.append(
            f"{weekend * 15 // 60} of the 24 forecast hours fall on a weekend, when the plant "
            "uses about half as much electricity."
        )
    mae_txt = f"{float(model.get('test_mae', 0)):.1f} kWh per 15 minutes"
    trust = f"On past data the forecast is off by {mae_txt} on average"
    if persistence_mae:
        gain = (1 - float(model.get("test_mae", 0)) / persistence_mae) * 100
        trust += f", {gain:.0f}% better than simply repeating yesterday"
    facts.append(
        trust + f" (model: {model.get('family', '?')}, version {model.get('version', '?')})."
    )
    if monitoring:
        if monitoring.get("retrain"):
            window = monitoring.get("current_window") or ["?", "?"]
            lo, hi = (pd.Timestamp(w).strftime("%d %B %Y") for w in window)
            facts.append(
                f"Monitoring alert: the latest monitoring run ({lo} to {hi}) found that recent "
                "data differ strongly from the data the model learned from, and the model's "
                f"error there was {monitoring.get('recent_mae', 0):.1f} kWh per 15 minutes. "
                "Retraining is recommended."
            )
        else:
            facts.append("Monitoring: no data drift or accuracy alert.")
    return facts


def render_facts(facts: list[str]) -> str:
    """Facts as a numbered list."""
    return "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))


def messages_for(
    facts: list[str], question: str, language: str = "en", history: list | None = None
) -> list[dict[str, str]]:
    """Build the chat messages for a briefing or a question.

    Args:
        facts: Output of :func:`build_facts`.
        question: The user's question, or :data:`BRIEFING`.
        language: ``en`` or ``fr``.
        history: Previous ``{"role", "content"}`` turns, oldest first.

    Returns:
        Messages for :meth:`OllamaClient.chat`.
    """
    system = SYSTEM.format(language=LANGUAGES.get(language, "English"), facts=render_facts(facts))
    return [
        {"role": "system", "content": system},
        *(history or [])[-6:],
        {"role": "user", "content": question},
    ]

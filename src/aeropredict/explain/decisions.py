"""Build causal, versioned maintenance explanations and deterministic bilingual text."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal

import numpy as np
import pandas as pd

from aeropredict.robustness.checks import CHECKS

SCHEMA_VERSION = "1.0.0"
WINDOW = 30
CASE_TYPES = Literal["point_estimate", "warning_fallback", "sensor_fault"]
CHECK_LABELS = {
    "en": {"repeat": "repeated values", "zero": "zero readings", "range": "out-of-range readings"},
    "tr": {
        "repeat": "tekrarlanan değerler",
        "zero": "sıfır okumalar",
        "range": "aralık dışı okumalar",
    },
}


@dataclass(frozen=True)
class DecisionContext:
    """Policy and numeric evidence at a single engine-cycle key."""

    subset: str
    unit_id: int
    cycle: int
    model: str
    fold: int | None
    kind: CASE_TYPES
    predicted_rul: float
    threshold: float
    bounds: tuple[float, float]
    maintenance_cycle: int | None
    ae_warning: bool | None
    ae_score: float | None = None
    ae_threshold: float | None = None
    warning_streak: int | None = None
    fixed_interval: int | None = None
    fault_sensor: int | None = None
    fault_steps: int | None = None


def explanation_schema() -> dict:
    """Load the packaged JSON Schema for API validation and consumers."""
    return json.loads(files(__package__).joinpath("schema.json").read_text(encoding="utf-8"))


def sensor_number(sensor: str) -> int:
    """Parse the C-MAPSS sensor number for stable sorting and output."""
    return int(sensor.removeprefix("sensor_"))


def ranked_sensors(contributions: Mapping[str, float]) -> tuple[list[str], str | None]:
    """Take the strongest negative drivers and the strongest positive counter-evidence."""
    if not all(np.isfinite(value) for value in contributions.values()):
        raise ValueError("Sensor attributions must be finite")
    ordered = sorted(contributions, key=lambda name: (contributions[name], sensor_number(name)))
    positive = [name for name in ordered if contributions[name] > 0]
    strongest = min(
        positive, key=lambda name: (-contributions[name], sensor_number(name)), default=None
    )
    return [name for name in ordered if contributions[name] < 0][:3], strongest


def causal_history(observations: pd.DataFrame, unit_id: int, cycle: int) -> pd.DataFrame:
    """Return a single engine prefix whose final observation is the requested cycle."""
    history = observations.loc[
        observations["unit_id"].eq(unit_id) & observations["cycle"].le(cycle)
    ].sort_values("cycle")
    if history.empty or int(history["cycle"].iloc[-1]) != cycle or not history["cycle"].is_unique:
        raise ValueError(
            f"Expected one observation per cycle through engine {unit_id}, cycle {cycle}"
        )
    return history


def _sensor_evidence(
    sensor: str, attribution: float, recent: pd.DataFrame, sigma: pd.Series
) -> dict:
    cycles = recent["cycle"].to_numpy(dtype=float)
    values = recent[sensor].to_numpy(dtype=float)
    spread = float(sigma[sensor])
    change = None
    if len(cycles) >= 2 and spread > 0 and np.isfinite(values).all():
        elapsed = cycles - cycles.mean()
        change = float((elapsed @ (values - values.mean())) / (elapsed @ elapsed))
        change = _number(change * (cycles[-1] - cycles[0]) / spread)
    return {
        "sensor": sensor_number(sensor),
        "shap_rul_cycles": float(attribution),
        "trend_sigma": change,
        "observed_cycles": len(cycles),
    }


def _number(value: float | None) -> float | None:
    if value is None:
        return None
    if not np.isfinite(value):
        raise ValueError("Decision evidence must be finite")
    return round(float(value), 2) or 0.0


def build_explanation(
    context: DecisionContext,
    observations: pd.DataFrame,
    contributions: Mapping[str, float],
    sigma: pd.Series,
    checks: Mapping[str, list[int]] | None,
    sources: Mapping[str, str],
) -> dict:
    """Build a JSON-ready record with evidence confined to the decision cycle."""
    recent = causal_history(observations, context.unit_id, context.cycle).tail(WINDOW)
    drivers, counter = ranked_sensors(contributions)
    flags = None if checks is None else {name: sorted(checks[name]) for name in CHECKS}
    reasons = []
    if context.ae_warning is not False:
        reasons.append("ae_warning" if context.ae_warning else "ae_unavailable")
    if flags is None:
        reasons.append("checks_unavailable")
    else:
        reasons.extend(name for name in CHECKS if flags[name])
    threshold_input = {
        "point_estimate": "predicted_rul",
        "warning_fallback": "m4_lower_bound",
        "sensor_fault": "clean_predicted_rul",
    }[context.kind]
    record = {
        "schema_version": SCHEMA_VERSION,
        "subset": context.subset,
        "unit_id": context.unit_id,
        "cycle": context.cycle,
        "model": context.model,
        "fold": context.fold,
        "type": context.kind,
        "predicted_rul": _number(context.predicted_rul),
        "threshold": {
            "input": threshold_input,
            "operator": "<=",
            "value": _number(context.threshold),
        },
        "m4_interval": {
            "level": 0.9,
            "lower": _number(context.bounds[0]),
            "upper": _number(context.bounds[1]),
        },
        "maintenance_cycle": context.maintenance_cycle,
        "drivers": [_sensor_evidence(name, contributions[name], recent, sigma) for name in drivers],
        "counter_evidence": (
            None
            if counter is None
            else _sensor_evidence(counter, contributions[counter], recent, sigma)
        ),
        "autoencoder": {
            "warning": context.ae_warning,
            "score": context.ae_score,
            "threshold": context.ae_threshold,
        },
        "sensor_checks": flags,
        "confidence": {"level": "low" if reasons else "normal", "reasons": reasons},
        "sources": dict(sources),
    }
    if context.kind == "warning_fallback":
        record["fallback"] = {
            "warning_streak": context.warning_streak,
            "fixed_interval": context.fixed_interval,
        }
    if context.kind == "sensor_fault":
        record["fault"] = {
            "kind": "zero",
            "sensor": context.fault_sensor,
            "cycles": context.fault_steps,
        }
    record["text"] = {language: render_text(record, language) for language in ("en", "tr")}
    return record


def _display(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _driver_text(driver: dict, language: str) -> str:
    sensor, change, count = (driver[key] for key in ("sensor", "trend_sigma", "observed_cycles"))
    if language == "en":
        if change is None:
            return f"sensor {sensor} (trend unavailable)"
        direction = "rising" if change > 0 else "falling" if change < 0 else "flat"
        sign = "+" if change >= 0 else "-"
        return f"sensor {sensor} {direction} ({sign}{_display(abs(change))}σ over {count} cycles)"
    if change is None:
        return f"sensör {sensor} (eğilim hesaplanamadı)"
    direction = "yükseliyor" if change > 0 else "düşüyor" if change < 0 else "sabit"
    sign = "+" if change >= 0 else "-"
    return f"sensör {sensor} {direction} ({count} döngüde {sign}{_display(abs(change))}σ)"


def _confidence_text(record: dict, language: str) -> str:
    reasons = record["confidence"]["reasons"]
    if not reasons:
        return "Confidence: normal." if language == "en" else "Güven: normal."
    labels = CHECK_LABELS[language] | (
        {
            "ae_warning": "autoencoder warning",
            "ae_unavailable": "autoencoder status unavailable",
            "checks_unavailable": "sensor checks unavailable",
        }
        if language == "en"
        else {
            "ae_warning": "otoenkoder uyarısı",
            "ae_unavailable": "otoenkoder durumu bilinmiyor",
            "checks_unavailable": "sensör kontrolleri yok",
        }
    )
    cause = ", ".join(labels[reason] for reason in reasons)
    return f"Confidence: low ({cause})." if language == "en" else f"Güven: düşük güven ({cause})."


def render_text(record: dict, language: Literal["en", "tr"]) -> str:
    """Render one of the fixed policy templates from the JSON values."""
    cycle = record["cycle"]
    rul = _display(record["predicted_rul"])
    threshold = _display(record["threshold"]["value"])
    maintenance = record["maintenance_cycle"]
    kind = record["type"]
    if kind == "warning_fallback":
        streak = record["fallback"]["warning_streak"]
        interval = record["fallback"]["fixed_interval"]
        lead = (
            f"At cycle {cycle}, {streak} consecutive warnings triggered the fixed schedule "
            f"(cycle {interval}); maintenance is scheduled for cycle {maintenance}. "
            f"The model predicted RUL {rul}."
            if language == "en"
            else f"{cycle}. döngüde art arda {streak} uyarı sabit takvimi devreye soktu "
            f"(döngü {interval}); bakım {maintenance}. döngüye planlandı. Kalan ömür tahmini {rul}."
        )
    elif kind == "sensor_fault":
        sensor, count = (record["fault"][key] for key in ("sensor", "cycles"))
        lead = (
            f"Fault check at cycle {cycle}: sensor {sensor} set to zero for {count} cycles. "
            f"Predicted RUL under injection: {rul}."
            if language == "en"
            else f"{cycle}. döngüde arıza denemesi: sensör {sensor}, {count} döngü boyunca sıfırlandı. "
            f"Arıza uygulandığında kalan ömür tahmini {rul}."
        )
    else:
        lead = (
            f"Maintenance recommended at cycle {cycle}: predicted RUL {rul} (≤ {threshold})."
            if language == "en"
            else f"{cycle}. döngüde bakım önerisi: kalan ömür tahmini {rul} (≤ {threshold})."
        )
    label = (
        "Model evidence for a lower RUL estimate"
        if language == "en"
        else "Modelin daha düşük kalan ömür tahmininde dayandığı kanıt"
    )
    absence = "none" if language == "en" else "yok"
    drivers = ", ".join(_driver_text(driver, language) for driver in record["drivers"]) or absence
    counter = record["counter_evidence"]
    counter_label = (
        "Model evidence for a higher RUL estimate"
        if language == "en"
        else "Modelin daha yüksek kalan ömür tahmininde dayandığı kanıt"
    )
    counter_text = absence if counter is None else _driver_text(counter, language)
    return (
        f"{lead} {label}: {drivers}. {counter_label}: {counter_text}. "
        f"{_confidence_text(record, language)}"
    )

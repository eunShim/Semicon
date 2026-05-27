"""Production-grade Streamlit dashboard for the interlock framework.

Run:
    streamlit run dashboard.py

Architecture:
    dashboard.py         — entry, page routing, sidebar event form, state init
    dashboard_xai.py     — pure XAI compute helpers
    dashboard_pages.py   — page renderers (Overview / Diagnose / History / Knowledge)
    dashboard_roadmap.py — 5-year roadmap demo tab

Equipment + sensor + rule catalog is now sourced from interlock.fab_catalog
(10 tool types, 30+ sensors, 25 interlock codes, 25 rules).
"""

from __future__ import annotations
import random
import time

import streamlit as st

from interlock import (
    Verdict,
    SensorReading,
    InterlockEvent,
    Feedback,
    RuleBasedClassifier,
    StatisticalClassifier,
    EnsembleClassifier,
    InterlockAgent,
)
from interlock.fab_catalog import (
    build_full_registry,
    build_full_kb,
    INTERLOCK_CODES,
    relevant_sensor_for,
    SENSOR_GROUPS,
    group_for_sensor,
)
from dashboard_pages import (
    page_overview,
    page_diagnose,
    page_history,
    page_knowledge,
)
from dashboard_roadmap import page_roadmap


DASHBOARD_VERSION = "0.6.2"


# ============================================================================
# Agent setup
# ============================================================================

def build_agent() -> InterlockAgent:
    return InterlockAgent(
        build_full_registry(),
        build_full_kb(),
        EnsembleClassifier([
            (RuleBasedClassifier(), 1.0),
            (StatisticalClassifier(), 1.0),
        ]),
    )


# ============================================================================
# Warmup — populates DriftMonitor + StatisticalClassifier + K-NN history
# ============================================================================

def warmup_agent(agent: InterlockAgent, n: int = 200, mistake_rate: float = 0.18, seed: int = 42):
    rng = random.Random(seed)

    valid_pairs = []
    for eq in agent.registry.all():
        for code in INTERLOCK_CODES:
            if relevant_sensor_for(code, eq) is None:
                continue
            applicable = agent.kb.applicable(
                InterlockEvent("probe", eq.equipment_id, "S", 0, code, ()),
                eq,
            )
            if applicable:
                valid_pairs.append((eq, code))

    if not valid_pairs:
        return [], []

    accuracy_series = []
    events_history = []

    for i in range(n):
        eq, code = rng.choice(valid_pairs)
        is_truly_genuine = rng.random() < 0.5
        relevant = relevant_sensor_for(code, eq)

        sensors = []
        for sname, spec in eq.sensor_specs.items():
            if is_truly_genuine and sname == relevant:
                # Push relevant sensor outside hard limits
                if rng.random() < 0.5:
                    val = spec.hard_max * (1.05 + rng.random() * 0.25)
                else:
                    span = spec.hard_max - spec.hard_min
                    val = spec.hard_min - rng.random() * span * 0.1
            else:
                val = rng.gauss(spec.nominal, spec.sigma * 0.4)
            sensors.append(SensorReading(sname, val))

        event = InterlockEvent(
            event_id=f"HIST-{i:04d}",
            equipment_id=eq.equipment_id,
            recipe_step="WARMUP",
            timestamp=time.time() - (n - i) * 30,
            interlock_code=code,
            sensors=tuple(sensors),
        )
        diag = agent.diagnose(event)

        if rng.random() < mistake_rate:
            if diag.verdict == Verdict.GENUINE:
                truth = Verdict.NUISANCE
            elif diag.verdict == Verdict.NUISANCE:
                truth = Verdict.GENUINE
            else:
                truth = Verdict.GENUINE if is_truly_genuine else Verdict.NUISANCE
        else:
            truth = diag.verdict if diag.verdict != Verdict.UNKNOWN else (
                Verdict.GENUINE if is_truly_genuine else Verdict.NUISANCE
            )

        agent.observe_feedback(Feedback(event.event_id, truth))
        events_history.append({
            "event": event,
            "diagnosis": diag,
            "feedback": truth.value,
            "source": "warmup",
        })
        if i % 8 == 0:
            accuracy_series.append(agent.health()["rolling_accuracy"])

    accuracy_series.append(agent.health()["rolling_accuracy"])
    return accuracy_series, events_history


# ============================================================================
# Session state
# ============================================================================

def init_state():
    if st.session_state.get("dashboard_version") != DASHBOARD_VERSION:
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.session_state.dashboard_version = DASHBOARD_VERSION

    if "agent" not in st.session_state:
        agent = build_agent()
        accuracy_series, warmup_history = warmup_agent(agent)
        st.session_state.agent = agent
        st.session_state.history = warmup_history
        st.session_state.event_counter = 0
        st.session_state.accuracy_series = accuracy_series


def all_interlock_codes(agent: InterlockAgent) -> list:
    codes = set()
    for r in agent.kb.all():
        codes.update(r.interlock_codes)
    return sorted(codes)


def submit_event(agent: InterlockAgent, eq_id: str, code: str, sensor_values: dict):
    st.session_state.event_counter = st.session_state.get("event_counter", 0) + 1
    event = InterlockEvent(
        event_id=f"DASH-{st.session_state.event_counter:04d}",
        equipment_id=eq_id,
        recipe_step="MANUAL",
        timestamp=time.time(),
        interlock_code=code,
        sensors=tuple(SensorReading(n, v) for n, v in sensor_values.items()),
    )
    diag = agent.diagnose(event)
    st.session_state.history.append({
        "event": event,
        "diagnosis": diag,
        "feedback": None,
        "source": "manual",
    })


def _scenario_callback(kind: str):
    eq_id = st.session_state.get("equipment_selector")
    code = st.session_state.get("code_selector")
    if not eq_id or not code:
        return
    agent: InterlockAgent = st.session_state.agent
    eq = agent.registry.get(eq_id)
    if eq is None:
        return
    rng = random.Random()
    relevant = relevant_sensor_for(code, eq)

    values: dict = {}
    for sname, spec in eq.sensor_specs.items():
        lo, hi = _sensor_input_bounds(spec)
        if kind == "severe" and sname == relevant:
            # Push just past hard_max (definitely triggers hard-limit rule)
            val = spec.hard_max + max(abs(spec.sigma) * 0.5, abs(spec.hard_max) * 0.05, 1e-6)
        elif kind == "normal":
            val = float(spec.nominal)
        elif kind == "borderline" and sname == relevant:
            val = float(spec.nominal + spec.sigma * rng.uniform(2.0, 3.5))
        elif kind == "random":
            val = float(rng.gauss(spec.nominal, spec.sigma * 2.0))
        else:
            val = float(spec.nominal)

        val = float(max(lo, min(hi, val)))  # clamp to widget bounds
        st.session_state[f"sensor_{eq_id}_{sname}"] = val
        values[sname] = val

    submit_event(agent, eq_id, code, values)


# ============================================================================
# Sidebar event input form (sensor-rich)
# ============================================================================

def _sensor_input_bounds(spec):
    """Compute generous input bounds that fit any scenario value."""
    span = max(abs(spec.hard_max - spec.hard_min), abs(spec.sigma) * 10, 1e-9)
    lo = min(
        spec.hard_min - span * 0.3,
        spec.nominal - abs(spec.sigma) * 10,
    )
    hi = max(
        spec.hard_max + span * 0.3,
        spec.hard_max * 1.5 if spec.hard_max > 0 else spec.hard_max * 0.5,
        spec.nominal + abs(spec.sigma) * 10,
    )
    return float(lo), float(hi)


def _render_sensor_inputs(eq_id: str, sensor_specs: dict) -> dict:
    """Group sensors by category, render number_input for each, return dict."""
    grouped: dict = {}
    for sname in sensor_specs:
        grouped.setdefault(group_for_sensor(sname), []).append(sname)

    values: dict = {}
    group_order = [g for g, _ in SENSOR_GROUPS] + ["기타"]
    for group_name in group_order:
        if group_name not in grouped:
            continue
        st.sidebar.markdown(f"**▸ {group_name}**")
        for sname in sorted(grouped[group_name]):
            spec = sensor_specs[sname]
            key = f"sensor_{eq_id}_{sname}"
            lo, hi = _sensor_input_bounds(spec)
            # Initialize once via session_state to avoid the "value + key" warning.
            if key not in st.session_state:
                st.session_state[key] = float(spec.nominal)
            step = max(abs(spec.sigma) / 5, 1e-9)
            values[sname] = st.sidebar.number_input(
                sname,
                min_value=lo,
                max_value=hi,
                step=float(step),
                format="%.4g",
                key=key,
                help=f"nominal={spec.nominal:g} ± {spec.sigma:g}σ, hard=[{spec.hard_min:g}, {spec.hard_max:g}]",
            )
    return values


def render_sidebar(agent: InterlockAgent):
    st.sidebar.header("📡 이벤트 입력")

    equipment_ids = [e.equipment_id for e in agent.registry.all()]
    eq_id = st.sidebar.selectbox("설비", equipment_ids, key="equipment_selector")
    eq = agent.registry.get(eq_id)
    st.sidebar.caption(f"Tool type: `{eq.tool_type}` · 센서 {len(eq.sensor_specs)}개")

    # Only show codes whose rule can actually fire on this equipment
    all_codes = all_interlock_codes(agent)
    applicable_codes = [c for c in all_codes if relevant_sensor_for(c, eq) is not None]

    if not applicable_codes:
        st.sidebar.error(f"⚠️ `{eq_id}`에 적용 가능한 인터락 코드가 없습니다 (카탈로그 누락)")
        return eq_id, all_codes[0] if all_codes else None, {}, False

    # If previously selected code is no longer applicable on the new equipment, reset
    current_code = st.session_state.get("code_selector")
    if current_code not in applicable_codes:
        st.session_state["code_selector"] = applicable_codes[0]

    code = st.sidebar.selectbox(
        "Interlock code",
        applicable_codes,
        key="code_selector",
        help=f"`{eq_id}`에 발화 가능한 코드만 표시: {len(applicable_codes)} / 전체 {len(all_codes)}",
    )
    relevant = relevant_sensor_for(code, eq)
    st.sidebar.success(f"✓ 적용 센서: `{relevant}`")

    with st.sidebar.expander(f"센서 값 입력 ({len(eq.sensor_specs)}개)", expanded=False):
        pass  # we'll render directly to sidebar below for visibility
    sensor_values = _render_sensor_inputs(eq_id, eq.sensor_specs)

    st.sidebar.divider()
    diagnose = st.sidebar.button("🔬 진단 실행", type="primary", use_container_width=True)

    st.sidebar.markdown("**시나리오 빠른 입력**")
    sc1, sc2 = st.sidebar.columns(2)
    sc1.button("🚨 심각", use_container_width=True, on_click=_scenario_callback, args=("severe",))
    sc2.button("✅ 정상", use_container_width=True, on_click=_scenario_callback, args=("normal",))
    sc3, sc4 = st.sidebar.columns(2)
    sc3.button("❓ 경계", use_container_width=True, on_click=_scenario_callback, args=("borderline",))
    sc4.button("🎲 임의", use_container_width=True, on_click=_scenario_callback, args=("random",))

    st.sidebar.divider()
    st.sidebar.markdown("**시스템**")
    if st.sidebar.button("♻️ 세션 초기화", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    return eq_id, code, sensor_values, diagnose


# ============================================================================
# Top KPI bar
# ============================================================================

def render_kpi_bar(agent: InterlockAgent):
    h = agent.health()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rolling Accuracy", f"{h['rolling_accuracy']:.1%}")
    c2.metric("Drift", "⚠️ Detected" if h["drift_detected"] else "✅ Stable")
    c3.metric("Equipment", h["equipment_count"])
    c4.metric("Rules", h["rule_count"])
    c5.metric("Total Events", len(st.session_state.get("history", [])))


# ============================================================================
# Main
# ============================================================================

def main():
    st.set_page_config(
        page_title="Interlock Analysis Dashboard",
        page_icon="🔬",
        layout="wide",
    )
    init_state()
    agent: InterlockAgent = st.session_state.agent

    st.title("🔬 Semiconductor Interlock Analysis Dashboard")
    st.caption(
        f"AI-agent · Explainable AI · Continual learning · "
        f"{len(agent.registry.all())} equipment / {len(INTERLOCK_CODES)} interlock codes / "
        f"{len(agent.kb.all())} rules"
    )

    render_kpi_bar(agent)
    st.divider()

    eq_id, code, sensor_values, do_diagnose = render_sidebar(agent)

    if do_diagnose:
        submit_event(agent, eq_id, code, sensor_values)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏠 Overview",
        "🔬 Diagnose (XAI)",
        "📜 History",
        "📚 Knowledge",
        "🗺️ Roadmap (5-yr)",
    ])
    with tab1:
        page_overview(agent)
    with tab2:
        page_diagnose(agent)
    with tab3:
        page_history(agent)
    with tab4:
        page_knowledge(agent)
    with tab5:
        page_roadmap(agent)


if __name__ == "__main__":
    main()

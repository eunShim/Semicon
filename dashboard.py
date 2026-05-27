"""Production-grade Streamlit dashboard for the interlock framework.

Run:
    streamlit run dashboard.py

Architecture:
    dashboard.py         — entry, page routing, sidebar event form, state init
    dashboard_xai.py     — pure XAI compute helpers
    dashboard_pages.py   — page renderers (Overview / Diagnose / History / Knowledge)

Pages:
    🏠 Overview   — fab status, equipment cards, alerts, accuracy trend
    🔬 Diagnose   — event input + rich XAI panels
    📜 History    — filterable diagnosis log + CSV export
    📚 Knowledge  — rule list with fire-rate and accuracy
"""

from __future__ import annotations
import random
import time

import streamlit as st

from interlock import (
    Verdict,
    SensorReading,
    InterlockEvent,
    SensorSpec,
    EquipmentSpec,
    EquipmentRegistry,
    KnowledgeBase,
    CallableRule,
    Feedback,
    RuleBasedClassifier,
    StatisticalClassifier,
    EnsembleClassifier,
    InterlockAgent,
)
from dashboard_pages import (
    page_overview,
    page_diagnose,
    page_history,
    page_knowledge,
)
from dashboard_roadmap import page_roadmap


DASHBOARD_VERSION = "0.5.0"


CODE_TO_SENSOR = {
    "PRESS_HIGH": "chamber_pressure",
    "TEMP_OOR": "temperature",
    "HUMID_HIGH": "humidity",
    "RF_FAULT": "rf_power",
    "FLOW_LOW": "gas_flow",
    "VAC_LEAK": "vacuum_level",
}


# ============================================================================
# Agent setup
# ============================================================================

def _make_hard_limit_rule(sensor_name: str, near_threshold: float = 0.5):
    def f(event, equipment):
        v = event.sensor(sensor_name)
        spec = equipment.spec_for(sensor_name)
        if v is None or spec is None:
            return None, ""
        if v > spec.hard_max:
            return Verdict.GENUINE, f"{sensor_name}={v:.2f} > hard_max {spec.hard_max}"
        if v < spec.hard_min:
            return Verdict.GENUINE, f"{sensor_name}={v:.2f} < hard_min {spec.hard_min}"
        if abs(v - spec.nominal) < spec.sigma * near_threshold:
            return Verdict.NUISANCE, f"{sensor_name}={v:.2f} ≈ nominal {spec.nominal}"
        return None, ""
    return f


def _make_zscore_rule(sensor_name: str, genuine_z: float = 4.0, nuisance_z: float = 1.0):
    def f(event, equipment):
        v = event.sensor(sensor_name)
        spec = equipment.spec_for(sensor_name)
        if v is None or spec is None or spec.sigma == 0:
            return None, ""
        z = (v - spec.nominal) / spec.sigma
        if abs(z) > genuine_z:
            return Verdict.GENUINE, f"{sensor_name} z={z:+.1f} (extreme)"
        if abs(z) < nuisance_z:
            return Verdict.NUISANCE, f"{sensor_name} z={z:+.1f} (within {nuisance_z}σ)"
        return None, ""
    return f


def build_agent() -> InterlockAgent:
    reg = EquipmentRegistry()
    reg.register(EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0,   1.0,    0.0,    20.0),
            "temperature":      SensorSpec("temperature",      200.0,  5.0,    100.0,  400.0),
            "humidity":         SensorSpec("humidity",         35.0,   5.0,    0.0,    60.0),
            "rf_power":         SensorSpec("rf_power",         1500.0, 50.0,   1000.0, 2000.0),
            "gas_flow":         SensorSpec("gas_flow",         50.0,   5.0,    10.0,   100.0),
        },
    ))
    reg.register(EquipmentSpec(
        equipment_id="CVD-07",
        tool_type="cvd",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 2.0,   0.2,   0.0,   5.0),
            "temperature":      SensorSpec("temperature",      450.0, 10.0,  300.0, 700.0),
            "humidity":         SensorSpec("humidity",         15.0,  3.0,   0.0,   30.0),
            "gas_flow":         SensorSpec("gas_flow",         200.0, 20.0,  50.0,  400.0),
            "vacuum_level":     SensorSpec("vacuum_level",     5.0,   0.5,   0.0,   10.0),
        },
    ))

    kb = KnowledgeBase()
    kb.add(CallableRule(
        rule_id="R-PRESS-001",
        description="압력 hard limit 초과 = genuine; nominal ±0.5σ = nuisance",
        interlock_codes=("PRESS_HIGH",),
        rule_func=_make_hard_limit_rule("chamber_pressure"),
    ))
    kb.add(CallableRule(
        rule_id="R-TEMP-001",
        description="온도 4σ 초과 = genuine; 1σ 이내 = nuisance",
        interlock_codes=("TEMP_OOR",),
        rule_func=_make_zscore_rule("temperature"),
    ))
    kb.add(CallableRule(
        rule_id="R-HUMID-001",
        description="습도 hard limit 초과 (수분 침투) = genuine",
        interlock_codes=("HUMID_HIGH",),
        rule_func=_make_hard_limit_rule("humidity"),
    ))
    kb.add(CallableRule(
        rule_id="R-RF-001",
        description="RF 출력 3σ 초과 = genuine; 1σ 이내 = nuisance (etcher 전용)",
        applies_to_tool="etcher",
        interlock_codes=("RF_FAULT",),
        rule_func=_make_zscore_rule("rf_power", genuine_z=3.0, nuisance_z=1.0),
    ))
    kb.add(CallableRule(
        rule_id="R-FLOW-001",
        description="가스 유량 hard_min 미달 = genuine (공급 부족)",
        interlock_codes=("FLOW_LOW",),
        rule_func=_make_hard_limit_rule("gas_flow"),
    ))
    kb.add(CallableRule(
        rule_id="R-VAC-001",
        description="진공도 hard limit 초과 = genuine (진공 누설, cvd 전용)",
        applies_to_tool="cvd",
        interlock_codes=("VAC_LEAK",),
        rule_func=_make_hard_limit_rule("vacuum_level"),
    ))

    return InterlockAgent(
        reg, kb,
        EnsembleClassifier([
            (RuleBasedClassifier(), 1.0),
            (StatisticalClassifier(), 1.0),
        ]),
    )


# ============================================================================
# Warmup — populates DriftMonitor + StatisticalClassifier + K-NN history
# ============================================================================

def warmup_agent(agent: InterlockAgent, n: int = 80, mistake_rate: float = 0.18, seed: int = 42):
    rng = random.Random(seed)

    valid_pairs = []
    for eq in agent.registry.all():
        for rule in agent.kb.all():
            if rule.applies_to_tool and rule.applies_to_tool != eq.tool_type:
                continue
            for code in rule.interlock_codes:
                valid_pairs.append((eq, code))

    accuracy_series = []
    events_history = []

    for i in range(n):
        eq, code = rng.choice(valid_pairs)
        is_truly_genuine = rng.random() < 0.5
        relevant = CODE_TO_SENSOR.get(code)

        sensors = []
        for sname, spec in eq.sensor_specs.items():
            if is_truly_genuine and sname == relevant:
                val = spec.hard_max * rng.uniform(1.05, 1.3)
            else:
                val = rng.gauss(spec.nominal, spec.sigma * 0.4)
            sensors.append(SensorReading(sname, val))

        event = InterlockEvent(
            event_id=f"HIST-{i:03d}",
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
        if i % 4 == 0:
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
    relevant = CODE_TO_SENSOR.get(code, "")

    values: dict = {}
    for sname, spec in eq.sensor_specs.items():
        if kind == "severe":
            val = float(spec.hard_max * 1.2) if sname == relevant else float(spec.nominal)
        elif kind == "normal":
            val = float(spec.nominal)
        elif kind == "borderline":
            val = float(spec.nominal + spec.sigma * rng.uniform(2.0, 3.5)) if sname == relevant else float(spec.nominal)
        else:
            val = float(rng.gauss(spec.nominal, spec.sigma * 2.0))
        st.session_state[f"sensor_{eq_id}_{sname}"] = val
        values[sname] = val

    submit_event(agent, eq_id, code, values)


# ============================================================================
# Sidebar event input form
# ============================================================================

def render_sidebar(agent: InterlockAgent):
    st.sidebar.header("📡 이벤트 입력")

    equipment_ids = [e.equipment_id for e in agent.registry.all()]
    eq_id = st.sidebar.selectbox("설비", equipment_ids, key="equipment_selector")
    eq = agent.registry.get(eq_id)
    st.sidebar.caption(f"Tool type: `{eq.tool_type}` · sensors: {len(eq.sensor_specs)}")

    code = st.sidebar.selectbox("Interlock code", all_interlock_codes(agent), key="code_selector")
    relevant = CODE_TO_SENSOR.get(code, "")
    if relevant and relevant not in eq.sensor_specs:
        st.sidebar.warning(f"⚠️ `{relevant}` 센서가 `{eq_id}`에 없음 → 규칙 미발화 가능")

    with st.sidebar.expander("센서 값", expanded=True):
        sensor_values: dict = {}
        for sname, spec in eq.sensor_specs.items():
            key = f"sensor_{eq_id}_{sname}"
            sensor_values[sname] = st.number_input(
                sname,
                value=float(st.session_state.get(key, spec.nominal)),
                min_value=float(spec.hard_min - spec.sigma * 5),
                max_value=float(spec.hard_max * 2),
                step=float(spec.sigma / 5),
                format="%.3f",
                key=key,
                help=f"nominal={spec.nominal} ± {spec.sigma}σ, hard=[{spec.hard_min}, {spec.hard_max}]",
            )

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
    st.caption("AI-agent-based real-time verdict · Explainable AI · Continual learning")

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

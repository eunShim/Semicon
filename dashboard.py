"""Streamlit dashboard for the interlock framework.

Run:
    streamlit run dashboard.py
"""

from __future__ import annotations
import random
import time

import pandas as pd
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


DASHBOARD_VERSION = "0.3.0"


CODE_TO_SENSOR = {
    "PRESS_HIGH": "chamber_pressure",
    "TEMP_OOR": "temperature",
    "HUMID_HIGH": "humidity",
    "RF_FAULT": "rf_power",
    "FLOW_LOW": "gas_flow",
    "VAC_LEAK": "vacuum_level",
}


def _make_hard_limit_rule(sensor_name: str, near_threshold: float = 0.5):
    def f(event, equipment):
        v = event.sensor(sensor_name)
        spec = equipment.spec_for(sensor_name)
        if v is None or spec is None:
            return None, ""
        if v > spec.hard_max:
            return Verdict.GENUINE, f"{sensor_name} {v:.2f} > hard_max {spec.hard_max}"
        if v < spec.hard_min:
            return Verdict.GENUINE, f"{sensor_name} {v:.2f} < hard_min {spec.hard_min}"
        if abs(v - spec.nominal) < spec.sigma * near_threshold:
            return Verdict.NUISANCE, f"{sensor_name} {v:.2f} near nominal"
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
            return Verdict.GENUINE, f"{sensor_name} z={z:+.1f} extreme"
        if abs(z) < nuisance_z:
            return Verdict.NUISANCE, f"{sensor_name} within {nuisance_z} sigma"
        return None, ""
    return f


def build_agent() -> InterlockAgent:
    reg = EquipmentRegistry()
    reg.register(EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0,   1.0,    0.0,   20.0),
            "temperature":      SensorSpec("temperature",      200.0,  5.0,    100.0, 400.0),
            "humidity":         SensorSpec("humidity",         35.0,   5.0,    0.0,   60.0),
            "rf_power":         SensorSpec("rf_power",         1500.0, 50.0,   1000.0, 2000.0),
            "gas_flow":         SensorSpec("gas_flow",         50.0,   5.0,    10.0,  100.0),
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
        description="RF 출력 3σ 초과 = genuine (전력 fault); 1σ 이내 = nuisance",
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
        description="진공도 hard limit 초과 = genuine (진공 누설)",
        applies_to_tool="cvd",
        interlock_codes=("VAC_LEAK",),
        rule_func=_make_hard_limit_rule("vacuum_level"),
    ))

    return InterlockAgent(
        reg,
        kb,
        EnsembleClassifier([
            (RuleBasedClassifier(), 1.0),
            (StatisticalClassifier(), 1.0),
        ]),
    )


def warmup_agent(agent: InterlockAgent, n: int = 80, mistake_rate: float = 0.18, seed: int = 42):
    """Inject synthetic history so the DriftMonitor and StatisticalClassifier
    start with realistic stats. ~mistake_rate of feedback intentionally
    disagrees with the model — simulates label noise / engineer override."""
    rng = random.Random(seed)

    valid_pairs = []
    for eq in agent.registry.all():
        for rule in agent.kb.all():
            if rule.applies_to_tool and rule.applies_to_tool != eq.tool_type:
                continue
            for code in rule.interlock_codes:
                valid_pairs.append((eq, code))
    if not valid_pairs:
        return []

    accuracy_series = []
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
            if diag.verdict != Verdict.UNKNOWN:
                truth = diag.verdict
            else:
                truth = Verdict.GENUINE if is_truly_genuine else Verdict.NUISANCE

        agent.observe_feedback(Feedback(event.event_id, truth))
        if i % 4 == 0:
            accuracy_series.append(agent.health()["rolling_accuracy"])

    accuracy_series.append(agent.health()["rolling_accuracy"])
    return accuracy_series


VERDICT_STYLE = {
    Verdict.GENUINE: ("🚨", "red", "GENUINE (실제 위험)"),
    Verdict.NUISANCE: ("✅", "green", "NUISANCE (오작동)"),
    Verdict.UNKNOWN: ("❓", "gray", "UNKNOWN (판단 보류)"),
}


def init_state():
    if st.session_state.get("dashboard_version") != DASHBOARD_VERSION:
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.session_state.dashboard_version = DASHBOARD_VERSION

    if "agent" not in st.session_state:
        st.session_state.agent = build_agent()
        st.session_state.history = []
        st.session_state.event_counter = 0
        st.session_state.accuracy_series = warmup_agent(st.session_state.agent)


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
    })


def _scenario_callback(kind: str):
    """Runs at click time, before next render — safe to set widget session state."""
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
        else:  # random
            val = float(rng.gauss(spec.nominal, spec.sigma * 2.0))
        st.session_state[f"sensor_{eq_id}_{sname}"] = val
        values[sname] = val

    submit_event(agent, eq_id, code, values)


def render_sidebar(agent: InterlockAgent):
    st.sidebar.header("📡 이벤트 입력")

    equipment_ids = [e.equipment_id for e in agent.registry.all()]
    eq_id = st.sidebar.selectbox("설비", equipment_ids, key="equipment_selector")
    eq = agent.registry.get(eq_id)
    st.sidebar.caption(f"Tool type: `{eq.tool_type}` · sensors: {len(eq.sensor_specs)}")

    code = st.sidebar.selectbox("Interlock code", all_interlock_codes(agent), key="code_selector")
    relevant = CODE_TO_SENSOR.get(code, "")
    if relevant and relevant not in eq.sensor_specs:
        st.sidebar.warning(f"⚠️ '{relevant}' 센서가 이 설비({eq_id})에 없습니다 → 규칙 미발화 가능")

    st.sidebar.divider()
    st.sidebar.markdown("**센서 값**")
    sensor_values: dict = {}
    for sname, spec in eq.sensor_specs.items():
        key = f"sensor_{eq_id}_{sname}"
        sensor_values[sname] = st.sidebar.number_input(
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

    st.sidebar.divider()
    st.sidebar.markdown("**시나리오 빠른 입력**")
    sc1, sc2 = st.sidebar.columns(2)
    sc1.button("🚨 심각", use_container_width=True, on_click=_scenario_callback, args=("severe",))
    sc2.button("✅ 정상", use_container_width=True, on_click=_scenario_callback, args=("normal",))
    sc3, sc4 = st.sidebar.columns(2)
    sc3.button("❓ 경계", use_container_width=True, on_click=_scenario_callback, args=("borderline",))
    sc4.button("🎲 임의", use_container_width=True, on_click=_scenario_callback, args=("random",))

    return eq_id, code, sensor_values, diagnose


def render_kpis(agent: InterlockAgent):
    h = agent.health()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rolling Accuracy", f"{h['rolling_accuracy']:.1%}")
    c2.metric("Drift", "⚠️ Detected" if h["drift_detected"] else "✅ Stable")
    c3.metric("Equipment", h["equipment_count"])
    c4.metric("Rules", h["rule_count"])


def render_latest_diagnosis(agent: InterlockAgent):
    latest = st.session_state.history[-1]
    diag = latest["diagnosis"]
    expl = diag.explanation
    event = latest["event"]

    emoji, color, label = VERDICT_STYLE[diag.verdict]

    st.markdown(f"### 최신 진단 — `{diag.event_id}` · `{event.equipment_id}` · `{event.interlock_code}`")
    head_cols = st.columns([1.2, 3])
    head_cols[0].markdown(f"## {emoji} :{color}[{label}]")
    head_cols[0].metric("Confidence", f"{expl.confidence:.1%}")
    head_cols[1].markdown("**설명**")
    head_cols[1].info(expl.summary)

    body_cols = st.columns([1.2, 1])

    with body_cols[0]:
        st.markdown("**센서 입력값 & z-score**")
        eq = agent.registry.get(event.equipment_id)
        rows = []
        for s in event.sensors:
            spec = eq.spec_for(s.name) if eq else None
            z = expl.sensor_deviations.get(s.name)
            rows.append({
                "sensor": s.name,
                "value": round(s.value, 3),
                "nominal": spec.nominal if spec else "-",
                "z-score": round(z, 2) if z is not None else "-",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if expl.sensor_deviations:
            df = pd.DataFrame({
                "sensor": list(expl.sensor_deviations.keys()),
                "z-score": [round(v, 3) for v in expl.sensor_deviations.values()],
            }).set_index("sensor")
            st.bar_chart(df, height=180)

    with body_cols[1]:
        st.markdown("**발화한 규칙**")
        if expl.contributing_rules:
            for rid in expl.contributing_rules:
                r = agent._rule_lookup.get(rid)
                if r:
                    st.markdown(f"- `{rid}` — {r.description}")
        else:
            st.caption("(발화한 규칙 없음 — 통계 분류기 또는 UNKNOWN)")

    st.divider()
    st.markdown("**엔지니어 피드백**")
    fb = st.columns([1, 1, 3])
    if fb[0].button("✅ 실제 GENUINE", use_container_width=True, disabled=latest["feedback"] is not None):
        agent.observe_feedback(Feedback(diag.event_id, Verdict.GENUINE))
        latest["feedback"] = "genuine"
        st.session_state.accuracy_series.append(agent.health()["rolling_accuracy"])
        st.rerun()
    if fb[1].button("⚪ 실제 NUISANCE", use_container_width=True, disabled=latest["feedback"] is not None):
        agent.observe_feedback(Feedback(diag.event_id, Verdict.NUISANCE))
        latest["feedback"] = "nuisance"
        st.session_state.accuracy_series.append(agent.health()["rolling_accuracy"])
        st.rerun()
    if latest["feedback"]:
        fb[2].success(f"피드백 저장됨: **{latest['feedback']}** → 통계 모델·드리프트 모니터 갱신됨")


def render_history():
    st.subheader("📜 진단 기록 (최근 20건)")
    rows = []
    for h in reversed(st.session_state.history[-20:]):
        d = h["diagnosis"]
        e = h["event"]
        rows.append({
            "event_id": d.event_id,
            "equipment": e.equipment_id,
            "interlock": e.interlock_code,
            "verdict": d.verdict.value,
            "confidence": f"{d.explanation.confidence:.1%}",
            "feedback": h["feedback"] or "—",
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.caption("(아직 진단 없음)")


def render_accuracy_chart():
    if not st.session_state.accuracy_series:
        return
    st.subheader("📈 Rolling Accuracy 추이")
    df = pd.DataFrame({"accuracy": st.session_state.accuracy_series})
    st.line_chart(df, height=240)


def main():
    st.set_page_config(
        page_title="Interlock Analysis Dashboard",
        page_icon="🔬",
        layout="wide",
    )
    init_state()
    agent: InterlockAgent = st.session_state.agent

    st.title("🔬 Semiconductor Interlock Analysis Dashboard")
    st.caption("AI-agent-based real-time verdict, explanation, and continual learning")

    render_kpis(agent)
    st.divider()

    eq_id, code, sensor_values, do_diagnose = render_sidebar(agent)

    if do_diagnose:
        submit_event(agent, eq_id, code, sensor_values)

    if not st.session_state.history:
        st.info("👈 사이드바에서 센서 값을 입력하거나 시나리오 버튼을 눌러 진단을 시작하세요.")
        return

    render_latest_diagnosis(agent)
    st.divider()

    cols = st.columns([2, 1])
    with cols[0]:
        render_history()
    with cols[1]:
        render_accuracy_chart()


if __name__ == "__main__":
    main()

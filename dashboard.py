"""Streamlit dashboard for the interlock framework.

Run:
    streamlit run dashboard.py
"""

from __future__ import annotations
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


def build_agent() -> InterlockAgent:
    reg = EquipmentRegistry()
    reg.register(EquipmentSpec(
        equipment_id="ETCH-01",
        tool_type="etcher",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
            "temperature": SensorSpec("temperature", 200.0, 5.0, 100.0, 400.0),
        },
    ))
    reg.register(EquipmentSpec(
        equipment_id="CVD-07",
        tool_type="cvd",
        sensor_specs={
            "chamber_pressure": SensorSpec("chamber_pressure", 2.0, 0.2, 0.0, 5.0),
            "temperature": SensorSpec("temperature", 450.0, 10.0, 300.0, 700.0),
        },
    ))

    def pressure_rule(event, equipment):
        p = event.sensor("chamber_pressure")
        spec = equipment.spec_for("chamber_pressure")
        if p is None or spec is None:
            return None, ""
        if p > spec.hard_max:
            return Verdict.GENUINE, f"pressure {p:.2f} > hard_max {spec.hard_max}"
        if abs(p - spec.nominal) < spec.sigma * 0.5:
            return Verdict.NUISANCE, f"pressure {p:.2f} near nominal"
        return None, ""

    def temp_rule(event, equipment):
        t = event.sensor("temperature")
        spec = equipment.spec_for("temperature")
        if t is None or spec is None:
            return None, ""
        z = (t - spec.nominal) / spec.sigma
        if abs(z) > 4:
            return Verdict.GENUINE, f"temperature z={z:+.1f} extreme"
        if abs(z) < 1:
            return Verdict.NUISANCE, "temperature within 1 sigma"
        return None, ""

    kb = KnowledgeBase()
    kb.add(CallableRule(
        rule_id="R-PRESS-001",
        description="Pressure beyond hard limit = genuine; near nominal = nuisance",
        applies_to_tool=None,
        interlock_codes=("PRESS_HIGH",),
        rule_func=pressure_rule,
    ))
    kb.add(CallableRule(
        rule_id="R-TEMP-001",
        description="Temperature beyond 4 sigma = genuine; within 1 sigma = nuisance",
        applies_to_tool=None,
        interlock_codes=("TEMP_OOR",),
        rule_func=temp_rule,
    ))

    return InterlockAgent(
        reg,
        kb,
        EnsembleClassifier([
            (RuleBasedClassifier(), 1.0),
            (StatisticalClassifier(), 1.0),
        ]),
    )


VERDICT_STYLE = {
    Verdict.GENUINE: ("🚨", "red", "GENUINE (실제 위험)"),
    Verdict.NUISANCE: ("✅", "green", "NUISANCE (오작동)"),
    Verdict.UNKNOWN: ("❓", "gray", "UNKNOWN (판단 보류)"),
}


def init_state():
    if "agent" not in st.session_state:
        st.session_state.agent = build_agent()
        st.session_state.history = []
        st.session_state.event_counter = 0
        st.session_state.accuracy_series = []


def render_sidebar(agent: InterlockAgent):
    st.sidebar.header("📡 이벤트 입력")

    equipment_ids = [e.equipment_id for e in agent.registry.all()]
    eq_id = st.sidebar.selectbox("설비", equipment_ids)
    eq = agent.registry.get(eq_id)
    st.sidebar.caption(f"Tool type: `{eq.tool_type}`")

    code = st.sidebar.selectbox("Interlock code", ["PRESS_HIGH", "TEMP_OOR"])

    st.sidebar.divider()
    st.sidebar.markdown("**센서 값**")
    sensor_values: dict = {}
    for sname, spec in eq.sensor_specs.items():
        sensor_values[sname] = st.sidebar.number_input(
            sname,
            value=float(spec.nominal),
            min_value=float(spec.hard_min - spec.sigma * 5),
            max_value=float(spec.hard_max * 2),
            step=float(spec.sigma / 5),
            format="%.3f",
            help=f"nominal={spec.nominal} ± {spec.sigma}σ, hard=[{spec.hard_min}, {spec.hard_max}]",
        )

    diagnose = st.sidebar.button("🔬 진단 실행", type="primary", use_container_width=True)

    st.sidebar.divider()
    st.sidebar.markdown("**시나리오 빠른 입력**")
    col1, col2 = st.sidebar.columns(2)
    quick = None
    if col1.button("심각", use_container_width=True):
        quick = "severe"
    if col2.button("정상", use_container_width=True):
        quick = "normal"

    return eq_id, code, sensor_values, diagnose, quick


def submit_event(agent: InterlockAgent, eq_id: str, code: str, sensor_values: dict):
    st.session_state.event_counter += 1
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

    emoji, color, label = VERDICT_STYLE[diag.verdict]

    st.markdown(f"### 최신 진단 — `{diag.event_id}`")
    head_cols = st.columns([1.2, 3])
    head_cols[0].markdown(f"## {emoji} :{color}[{label}]")
    head_cols[0].metric("Confidence", f"{expl.confidence:.1%}")
    head_cols[1].markdown("**설명**")
    head_cols[1].info(expl.summary)

    body_cols = st.columns([1, 1])

    with body_cols[0]:
        st.markdown("**센서 편차 (z-score)**")
        if expl.sensor_deviations:
            df = pd.DataFrame({
                "sensor": list(expl.sensor_deviations.keys()),
                "z-score": [round(v, 3) for v in expl.sensor_deviations.values()],
            }).set_index("sensor")
            st.bar_chart(df, height=220)
        else:
            st.caption("(센서 편차 정보 없음)")

    with body_cols[1]:
        st.markdown("**발화한 규칙**")
        if expl.contributing_rules:
            for rid in expl.contributing_rules:
                r = agent._rule_lookup.get(rid)
                if r:
                    st.markdown(f"- `{rid}` — {r.description}")
        else:
            st.caption("(발화 규칙 없음)")

    st.divider()
    st.markdown("**엔지니어 피드백**")
    fb = st.columns([1, 1, 1, 3])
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
        fb[3].success(f"피드백 저장됨: **{latest['feedback']}** → 통계 모델 갱신됨")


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
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_accuracy_chart():
    if not st.session_state.accuracy_series:
        return
    st.subheader("📈 Rolling Accuracy 추이")
    df = pd.DataFrame({"accuracy": st.session_state.accuracy_series})
    st.line_chart(df, height=200)


def apply_quick_scenario(eq_id: str, code: str, agent: InterlockAgent, kind: str):
    eq = agent.registry.get(eq_id)
    values = {}
    for sname, spec in eq.sensor_specs.items():
        if kind == "severe":
            if sname == "chamber_pressure" and code == "PRESS_HIGH":
                values[sname] = spec.hard_max * 1.2
            elif sname == "temperature" and code == "TEMP_OOR":
                values[sname] = spec.nominal + spec.sigma * 5
            else:
                values[sname] = spec.nominal
        else:
            values[sname] = spec.nominal
    submit_event(agent, eq_id, code, values)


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

    eq_id, code, sensor_values, do_diagnose, quick = render_sidebar(agent)

    if do_diagnose:
        submit_event(agent, eq_id, code, sensor_values)
    if quick:
        apply_quick_scenario(eq_id, code, agent, quick)

    if not st.session_state.history:
        st.info("👈 사이드바에서 센서 값을 입력하고 **진단 실행**을 클릭하거나, **심각/정상** 버튼으로 빠른 시나리오를 실행하세요.")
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

"""Page renderers for the dashboard tabs.

Each page is a function that takes the agent and renders its UI.
All Streamlit calls live here; the entry point in dashboard.py just routes.
"""

from __future__ import annotations
import time

import pandas as pd
import streamlit as st

from interlock import (
    Verdict,
    Feedback,
    InterlockAgent,
)
from dashboard_xai import (
    diagnose_clean,
    per_classifier_inspection,
    rule_trace,
    counterfactual_sweep,
    flip_points,
    find_similar_events,
    rule_fire_stats,
    equipment_summaries,
)


VERDICT_BADGE = {
    Verdict.GENUINE.value: ("🚨", "red", "GENUINE"),
    Verdict.NUISANCE.value: ("✅", "green", "NUISANCE"),
    Verdict.UNKNOWN.value: ("❓", "gray", "UNKNOWN"),
}


# ============================================================================
# Page: Overview
# ============================================================================

def page_overview(agent: InterlockAgent):
    st.subheader("팹 운영 현황")

    history = st.session_state.get("history", [])
    if not history:
        st.info("아직 데이터가 없습니다.")
        return

    summaries = equipment_summaries(agent, history)

    # Fab-wide KPIs
    total_events = sum(s["total_events"] for s in summaries)
    total_genuine = sum(s["genuine_count"] for s in summaries)
    total_nuisance = sum(s["nuisance_count"] for s in summaries)
    active_eqs = sum(1 for s in summaries if s["total_events"] > 0)
    kpi = st.columns(4)
    kpi[0].metric("총 이벤트", total_events)
    kpi[1].metric("🚨 Genuine", total_genuine)
    kpi[2].metric("✅ Nuisance", total_nuisance)
    kpi[3].metric("활성 설비", f"{active_eqs} / {len(summaries)}")

    st.divider()

    # Equipment cards — 4 per row, bordered, compact
    st.markdown("#### 설비별 활동 (최근 워밍업 + 수동 진단 합산)")

    # Sort: most active first
    sorted_summaries = sorted(summaries, key=lambda s: -s["total_events"])
    ROW_SIZE = 4
    for i in range(0, len(sorted_summaries), ROW_SIZE):
        row = sorted_summaries[i:i + ROW_SIZE]
        cols = st.columns(ROW_SIZE)
        for col, s in zip(cols, row):
            with col:
                with st.container(border=True):
                    verdict_str = s["last_verdict"] or "—"
                    emoji = VERDICT_BADGE.get(verdict_str, ("·", "", ""))[0]

                    st.markdown(f"**`{s['equipment_id']}`**")
                    st.caption(f"`{s['tool_type']}` · {s['sensor_count']} sensors")

                    if s["total_events"] > 0:
                        ev = s["total_events"]
                        gen_pct = s["genuine_count"] / ev if ev else 0
                        st.markdown(
                            f"📊 {ev}건 · 🚨 {s['genuine_count']} · "
                            f"✅ {s['nuisance_count']} · ❓ {s['unknown_count']}"
                        )
                        st.progress(min(gen_pct, 1.0), text=f"Genuine 비율 {gen_pct:.0%}")
                        st.caption(f"최근: {emoji} `{verdict_str}`")
                    else:
                        st.caption("(이벤트 없음)")

    st.divider()

    st.subheader("🚨 미확인 GENUINE 알람 (최근 10건)")
    alerts = [
        h for h in reversed(history)
        if h["diagnosis"].verdict == Verdict.GENUINE and not h.get("feedback")
    ][:10]
    if not alerts:
        st.success("미확인 알람 없음")
    else:
        rows = [{
            "event_id": h["diagnosis"].event_id,
            "equipment": h["event"].equipment_id,
            "interlock": h["event"].interlock_code,
            "confidence": f"{h['diagnosis'].explanation.confidence:.1%}",
            "fired_rules": ", ".join(h["diagnosis"].explanation.contributing_rules) or "—",
        } for h in alerts]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.divider()

    st.subheader("📈 Rolling Accuracy 추이")
    series = st.session_state.get("accuracy_series", [])
    if series:
        df = pd.DataFrame({"accuracy": series})
        st.line_chart(df, height=240)
    else:
        st.caption("(데이터 없음)")


# ============================================================================
# Page: Diagnose — the rich XAI page
# ============================================================================

def page_diagnose(agent: InterlockAgent):
    history = st.session_state.get("history", [])
    dashboard_history = [h for h in history if h.get("source") == "manual"]

    if not dashboard_history:
        st.info("👈 사이드바에서 시나리오 버튼을 누르거나 센서 값을 입력해 진단을 시작하세요.")
        return

    latest = dashboard_history[-1]
    diag = latest["diagnosis"]
    event = latest["event"]
    eq = agent.registry.get(event.equipment_id)

    _render_verdict_card(diag, event)
    st.divider()

    cols = st.columns(2)
    with cols[0]:
        _render_classifier_breakdown(agent, event)
    with cols[1]:
        _render_sensor_gauges(event, eq, diag.explanation.sensor_deviations)

    st.divider()

    _render_rule_trace(agent, event)

    st.divider()

    cols2 = st.columns([1, 1])
    with cols2[0]:
        _render_counterfactual(agent, event, eq)
    with cols2[1]:
        _render_similar_events(event, eq, history)

    st.divider()
    _render_feedback(agent, latest)


def _render_verdict_card(diag, event):
    emoji, color, label = VERDICT_BADGE[diag.verdict.value]
    st.markdown(
        f"### 최신 진단 — `{diag.event_id}` · "
        f"`{event.equipment_id}` · `{event.interlock_code}`"
    )
    cols = st.columns([1.2, 3])
    cols[0].markdown(f"## {emoji} :{color}[{label}]")
    cols[0].metric("Confidence", f"{diag.explanation.confidence:.1%}")
    cols[1].markdown("**설명**")
    cols[1].info(diag.explanation.summary)


def _render_classifier_breakdown(agent: InterlockAgent, event):
    st.markdown("#### 🧠 분류기별 기여도 (Ensemble Breakdown)")
    rows = per_classifier_inspection(agent, event)
    if not rows:
        st.caption("(분류기 정보 없음)")
        return

    df = pd.DataFrame(rows)[["name", "verdict", "confidence", "weight", "contribution"]]
    st.dataframe(df, hide_index=True, use_container_width=True)

    chart_df = pd.DataFrame({
        "classifier": [r["name"] for r in rows],
        "contribution": [r["contribution"] for r in rows],
    }).set_index("classifier")
    st.bar_chart(chart_df, height=160)
    st.caption(
        "contribution = weight × confidence (UNKNOWN인 분류기는 0). "
        "최종 verdict는 contribution 합이 가장 큰 verdict로 결정됩니다."
    )


def _render_sensor_gauges(event, eq, devs):
    st.markdown("#### 📊 센서 진단 카드")
    if eq is None:
        st.caption("(설비 정보 없음)")
        return

    for s in event.sensors:
        spec = eq.spec_for(s.name)
        if spec is None:
            continue
        z = devs.get(s.name, 0.0)
        delta = s.value - spec.nominal

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric(
                s.name,
                f"{s.value:.2f}",
                f"{delta:+.2f} vs nominal",
            )
            st.caption(f"z = {z:+.2f}σ")

        with c2:
            lo, hi = spec.hard_min, spec.hard_max
            span = max(hi - lo, 1e-9)
            ratio = max(0.0, min(1.0, (s.value - lo) / span))
            color = "🟢" if abs(z) < 1 else "🟡" if abs(z) < 3 else "🔴"
            st.progress(ratio, text=f"{color}  [{lo} ─── {spec.nominal} ─── {hi}]  value={s.value:.2f}")


def _render_rule_trace(agent: InterlockAgent, event):
    st.markdown("#### 📋 규칙 추적 (Rule Trace)")
    rows = rule_trace(agent, event)
    if not rows:
        st.caption("(규칙 없음)")
        return

    df = pd.DataFrame(rows)
    df["status"] = df["status"].map({
        "fired": "🟢 발화",
        "applicable_silent": "🟡 적용가능·미발화",
        "not_applicable": "⚪ 비적용",
    })
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption(
        "🟢 발화: 규칙이 verdict를 결정함. "
        "🟡 적용가능·미발화: 이 이벤트에 적용되나 조건이 회색지대라 의견 보류. "
        "⚪ 비적용: 도구/코드 필터에 맞지 않음."
    )


def _render_counterfactual(agent: InterlockAgent, event, eq):
    st.markdown("#### 🔄 Counterfactual: 어떻게 하면 verdict가 바뀔까?")
    if eq is None:
        st.caption("(설비 정보 없음)")
        return

    sensor_names = [s.name for s in event.sensors]
    target = st.selectbox(
        "탐색할 센서",
        sensor_names,
        key=f"cf_sensor_{event.event_id}",
        help="이 센서의 값을 변화시키면 verdict가 어떻게 바뀌는지 봅니다 (다른 센서는 고정).",
    )

    sweep = counterfactual_sweep(agent, event, target, n_steps=30)
    if not sweep:
        st.caption("(스윕 불가)")
        return

    bands = flip_points(sweep)
    band_rows = [{
        "verdict": b["verdict"],
        f"{target} ∈": f"[{b['lo']:.2f}, {b['hi']:.2f}]",
    } for b in bands]
    st.dataframe(pd.DataFrame(band_rows), hide_index=True, use_container_width=True)

    confidence_chart = pd.DataFrame({
        target: [r["value"] for r in sweep],
        "P(genuine 추정)": [
            r["confidence"] if r["verdict"] == "genuine"
            else (1 - r["confidence"]) if r["verdict"] == "nuisance"
            else 0.5
            for r in sweep
        ],
    }).set_index(target)
    st.line_chart(confidence_chart, height=180)
    st.caption(f"※ 다른 센서는 현재 이벤트 값 그대로 고정 · 현재 입력값: `{next((s.value for s in event.sensors if s.name == target), '?')}`")


def _render_similar_events(event, eq, history):
    st.markdown("#### 🔍 유사 과거 이벤트 (Top 5)")
    if eq is None:
        st.caption("(설비 정보 없음)")
        return

    similar = find_similar_events(event, eq, history, k=5)
    if not similar:
        st.caption("(유사 이벤트 없음)")
        return

    rows = []
    for dist, h in similar:
        d = h["diagnosis"]
        e = h["event"]
        rows.append({
            "distance": dist,
            "event_id": d.event_id,
            "interlock": e.interlock_code,
            "verdict": d.verdict.value,
            "feedback": h.get("feedback") or "—",
            "source": h.get("source") or "—",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        "z-score 벡터의 유클리드 거리 기준. "
        "같은 설비의 과거 이벤트 중에서만 검색. distance 작을수록 유사."
    )


def _render_feedback(agent: InterlockAgent, latest: dict):
    diag = latest["diagnosis"]
    st.markdown("#### 💬 엔지니어 피드백")
    cols = st.columns([1, 1, 3])
    disabled = latest.get("feedback") is not None

    if cols[0].button("✅ 실제 GENUINE", use_container_width=True, disabled=disabled, key=f"fb_g_{diag.event_id}"):
        agent.observe_feedback(Feedback(diag.event_id, Verdict.GENUINE))
        latest["feedback"] = "genuine"
        st.session_state.accuracy_series.append(agent.health()["rolling_accuracy"])
        st.rerun()
    if cols[1].button("⚪ 실제 NUISANCE", use_container_width=True, disabled=disabled, key=f"fb_n_{diag.event_id}"):
        agent.observe_feedback(Feedback(diag.event_id, Verdict.NUISANCE))
        latest["feedback"] = "nuisance"
        st.session_state.accuracy_series.append(agent.health()["rolling_accuracy"])
        st.rerun()
    if latest.get("feedback"):
        cols[2].success(f"피드백: **{latest['feedback']}** → 통계 모델·드리프트 모니터 갱신됨")


# ============================================================================
# Page: History
# ============================================================================

def page_history(agent: InterlockAgent):
    history = st.session_state.get("history", [])
    if not history:
        st.info("기록 없음")
        return

    st.subheader("📜 진단 기록 (필터링)")

    c1, c2, c3, c4 = st.columns(4)
    eq_options = ["전체"] + [e.equipment_id for e in agent.registry.all()]
    f_eq = c1.selectbox("설비", eq_options, key="hist_eq")

    code_options = ["전체"] + sorted({h["event"].interlock_code for h in history})
    f_code = c2.selectbox("Interlock code", code_options, key="hist_code")

    verdict_options = ["전체", "genuine", "nuisance", "unknown"]
    f_verdict = c3.selectbox("Verdict", verdict_options, key="hist_verdict")

    source_options = ["전체", "manual", "warmup"]
    f_source = c4.selectbox("Source", source_options, key="hist_source", index=1)

    filtered = history
    if f_eq != "전체":
        filtered = [h for h in filtered if h["event"].equipment_id == f_eq]
    if f_code != "전체":
        filtered = [h for h in filtered if h["event"].interlock_code == f_code]
    if f_verdict != "전체":
        filtered = [h for h in filtered if h["diagnosis"].verdict.value == f_verdict]
    if f_source != "전체":
        filtered = [h for h in filtered if h.get("source") == f_source]

    st.caption(f"전체 {len(history)}건 중 {len(filtered)}건 표시")

    rows = []
    for h in reversed(filtered):
        d = h["diagnosis"]
        e = h["event"]
        rows.append({
            "event_id": d.event_id,
            "equipment": e.equipment_id,
            "interlock": e.interlock_code,
            "verdict": d.verdict.value,
            "confidence": f"{d.explanation.confidence:.1%}",
            "feedback": h.get("feedback") or "—",
            "source": h.get("source") or "—",
            "fired_rules": ", ".join(d.explanation.contributing_rules) or "—",
        })

    if not rows:
        st.caption("(필터 결과 없음)")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True, height=420)

    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "📥 CSV 다운로드",
        data=csv,
        file_name=f"interlock_history_{int(time.time())}.csv",
        mime="text/csv",
    )


# ============================================================================
# Page: Knowledge
# ============================================================================

def page_knowledge(agent: InterlockAgent):
    st.subheader("📚 지식베이스 — 규칙 및 발화 통계")

    history = st.session_state.get("history", [])
    rows = rule_fire_stats(agent, history)
    if not rows:
        st.caption("(규칙 없음)")
        return

    df = pd.DataFrame(rows)
    df["accuracy"] = df["accuracy"].map(
        lambda v: f"{v:.1%}" if isinstance(v, (int, float)) else "—"
    )
    df = df[["rule_id", "description", "applies_to_tool", "interlock_codes",
             "fires", "total_seen", "correct", "accuracy"]]
    df.columns = ["rule_id", "설명", "적용 도구", "코드", "발화 횟수",
                  "피드백 수신", "정답 일치", "정확도"]
    st.dataframe(df, hide_index=True, use_container_width=True)

    st.divider()

    st.subheader("규칙별 발화 횟수")
    chart_df = pd.DataFrame({
        "rule_id": [r["rule_id"] for r in rows],
        "fires": [r["fires"] for r in rows],
    }).set_index("rule_id")
    st.bar_chart(chart_df, height=240)

    st.caption(
        "정확도 = 발화 후 피드백을 받은 이벤트 중 verdict가 실제와 일치한 비율. "
        "발화 횟수가 0인 규칙은 데모 데이터에 해당 패턴이 안 나타났다는 의미입니다."
    )

"""5-year roadmap demo page — exercises every extension subpackage.

Loaded into the dashboard as the '🗺️ Roadmap' tab.
"""

from __future__ import annotations
import time

import pandas as pd
import streamlit as st

from interlock import (
    Verdict, SensorReading, InterlockEvent, SensorSpec, EquipmentSpec,
    EquipmentRegistry, KnowledgeBase, CallableRule, Feedback,
    RuleBasedClassifier, StatisticalClassifier, EnsembleClassifier,
    InterlockAgent,
)
from interlock.extensions.y1_imbalanced import (
    smote_like_oversample, WeightedStatisticalClassifier,
    IsolationAnomalyScorer, anomaly_score, CorrelationMonitor,
)
from interlock.extensions.y2_transformer_xai import (
    AttentionClassifier, AttentionExplainer,
)
from interlock.extensions.y3_rag import (
    DocumentStore, TFIDFRetriever, MockLLM, RAGAgent,
)
from interlock.extensions.y3_rag.document_store import seed_demo_docs
from interlock.extensions.y4_ficl import (
    FederatedAgent, FederatedNetwork, ContextWindow,
)
from interlock.extensions.y5_meta import MetaLearner


# ============================================================================
# State setup — once per session, attaches Y1–Y5 components to st.session_state
# ============================================================================

def init_roadmap_state(agent: InterlockAgent, history: list):
    if "isolation_scorer" not in st.session_state:
        scorer = IsolationAnomalyScorer()
        for h in history:
            if h.get("feedback") == "nuisance":
                eq = agent.registry.get(h["event"].equipment_id)
                if eq:
                    scorer.update(h["event"], eq)
        st.session_state.isolation_scorer = scorer

    if "correlation_monitor" not in st.session_state:
        mon = CorrelationMonitor()
        for h in history:
            eq = agent.registry.get(h["event"].equipment_id)
            if eq:
                mon.update(h["event"], eq)
        st.session_state.correlation_monitor = mon

    if "attention_classifier" not in st.session_state:
        st.session_state.attention_classifier = AttentionClassifier()

    if "rag_agent" not in st.session_state:
        store = DocumentStore()
        seed_demo_docs(store)
        retriever = TFIDFRetriever(store)
        st.session_state.rag_agent = RAGAgent(retriever, MockLLM())
        st.session_state.document_store = store

    if "federated_network" not in st.session_state:
        net = _build_demo_federated_network()
        st.session_state.federated_network = net

    if "meta_learner" not in st.session_state:
        st.session_state.meta_learner = MetaLearner(agent)


def _build_demo_federated_network() -> FederatedNetwork:
    """3 simulated sites with their own local data."""
    import random
    net = FederatedNetwork()
    rng = random.Random(1)
    for i, site_id in enumerate(["SITE-Hwaseong", "SITE-Pyeongtaek", "SITE-Xian"]):
        reg = EquipmentRegistry()
        reg.register(EquipmentSpec(
            equipment_id="ETCH-01", tool_type="etcher",
            sensor_specs={
                "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
                "temperature": SensorSpec("temperature", 200.0, 5.0, 100.0, 400.0),
            },
        ))
        agent = InterlockAgent(
            reg, KnowledgeBase(),
            EnsembleClassifier([
                (RuleBasedClassifier(), 1.0),
                (StatisticalClassifier(), 1.0),
            ]),
        )
        fed = FederatedAgent(site_id=site_id, agent=agent)
        for j in range(20):
            is_g = rng.random() < (0.3 + 0.1 * i)
            ev = InterlockEvent(
                event_id=f"{site_id}-{j}",
                equipment_id="ETCH-01",
                recipe_step="MAIN", timestamp=time.time(),
                interlock_code="PRESS_HIGH",
                sensors=(
                    SensorReading("chamber_pressure", 25.0 if is_g else 10.0 + rng.gauss(0, 0.5)),
                    SensorReading("temperature", 200.0 + rng.gauss(0, 2.0)),
                ),
            )
            fed.handle_event(ev)
            fed.receive_feedback(
                Feedback(ev.event_id, Verdict.GENUINE if is_g else Verdict.NUISANCE),
                event=ev,
            )
        net.register_site(fed)
    return net


# ============================================================================
# Year 1 — Imbalanced + high-precision detection
# ============================================================================

def render_y1(agent: InterlockAgent, history: list):
    st.markdown("### 1차년도 — 데이터 불균형 + 고정밀 이상탐지")
    st.caption("`interlock.extensions.y1_imbalanced`")

    # Class balance
    counts = {"genuine": 0, "nuisance": 0, "unknown": 0}
    for h in history:
        fb = h.get("feedback") or "unknown"
        if fb in counts:
            counts[fb] += 1
    total = sum(counts.values()) or 1
    minority_ratio = counts["genuine"] / total

    c1, c2, c3 = st.columns(3)
    c1.metric("Genuine 이벤트", counts["genuine"], f"{minority_ratio:.1%}")
    c2.metric("Nuisance 이벤트", counts["nuisance"])
    c3.metric("Unknown 이벤트", counts["unknown"])

    if minority_ratio < 0.3:
        st.warning(f"⚠️ 클래스 불균형 감지 — Genuine 비율 {minority_ratio:.1%}. SMOTE 권장.")
    else:
        st.success(f"✅ 클래스 균형 양호 — Genuine 비율 {minority_ratio:.1%}")

    if st.button("🧪 SMOTE-like 오버샘플 실행", key="y1_smote"):
        labeled = [
            (h["event"], Verdict.GENUINE if h["feedback"] == "genuine" else Verdict.NUISANCE)
            for h in history if h.get("feedback") in ("genuine", "nuisance")
        ]
        result = smote_like_oversample(labeled, target_ratio=1.0, seed=1)
        st.success(
            f"원본 {sum(result.original_count.values())}건 → "
            f"오버샘플 후 {len(result.events)}건 "
            f"(합성 {result.synthetic_count}건 추가)"
        )

    st.divider()

    st.markdown("**Isolation 기반 이상탐지 (label-free)**")
    scorer = st.session_state.isolation_scorer
    dashboard_history = [h for h in history if h.get("source") == "manual"]
    if not dashboard_history:
        st.info("Diagnose 탭에서 이벤트를 진단하면 여기에 score가 표시됩니다.")
    else:
        latest = dashboard_history[-1]
        eq = agent.registry.get(latest["event"].equipment_id)
        if eq:
            s = scorer.score(latest["event"], eq)
            verdict, conf = scorer.verdict(latest["event"], eq, threshold=3.0)
            c1, c2 = st.columns(2)
            c1.metric("Anomaly score", f"{s:.2f}", help=">3.0 → 진성 의심")
            c2.metric("Isolation verdict", verdict.value, f"conf={conf:.1%}")

    st.divider()

    st.markdown("**연관성 불일치 분석 (CorrelationMonitor)**")
    mon = st.session_state.correlation_monitor
    if dashboard_history:
        latest = dashboard_history[-1]
        eq = agent.registry.get(latest["event"].equipment_id)
        if eq:
            dev = mon.deviation_score(latest["event"], eq)
            if dev:
                rows = [{"sensor_pair": f"{a} ↔ {b}", "deviation_score": z}
                        for (a, b), z in sorted(dev.items(), key=lambda kv: kv[1], reverse=True)]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.caption("점수 > 3.0 = 평소 상관 패턴 깨짐, 진성 가능성")
            else:
                st.caption("(아직 충분한 상관 통계 없음)")


# ============================================================================
# Year 2 — Transformer-style attention XAI
# ============================================================================

def render_y2(agent: InterlockAgent, history: list):
    st.markdown("### 2차년도 — Transformer 기반 XAI")
    st.caption("`interlock.extensions.y2_transformer_xai` · self-attention으로 센서별 중요도 산출")

    dashboard_history = [h for h in history if h.get("source") == "manual"]
    if not dashboard_history:
        st.info("Diagnose 탭에서 진단을 먼저 실행하세요.")
        return

    latest = dashboard_history[-1]
    event = latest["event"]
    eq = agent.registry.get(event.equipment_id)
    if eq is None:
        st.warning("설비 정보 없음")
        return

    attn_clf = st.session_state.attention_classifier
    attn_clf.classify(event, eq, rules=[])
    explainer = AttentionExplainer(attn_clf)

    importance = explainer.per_sensor_importance()
    if not importance:
        st.caption("(attention 계산 실패)")
        return

    st.markdown(f"**`{event.event_id}` 에 대한 self-attention 중요도**")
    df = pd.DataFrame([
        {"순위": rank, "sensor": name, "attention": f"{w:.1%}"}
        for name, w, rank in importance
    ])
    st.dataframe(df, hide_index=True, use_container_width=True)

    chart_df = pd.DataFrame({
        "sensor": [n for n, _, _ in importance],
        "attention": [w for _, w, _ in importance],
    }).set_index("sensor")
    st.bar_chart(chart_df, height=240)

    st.info(f"💡 {explainer.explain_text()}")
    st.caption(
        "각 센서가 다른 센서들로부터 받은 attention 가중치 합 (col-sum). "
        "이상치 패턴을 가진 센서에 자연스럽게 attention이 몰립니다. "
        "프로덕션에선 PyTorch 기반 Transformer + 학습 단계 추가."
    )


# ============================================================================
# Year 3 — Domain RAG + LLM
# ============================================================================

def render_y3(agent: InterlockAgent, history: list):
    st.markdown("### 3차년도 — 반도체 도메인 RAG + LLM")
    st.caption("`interlock.extensions.y3_rag` · TF-IDF 기반 검색 + LLM 응답 (Mock LLM, 실제 API로 교체 가능)")

    rag = st.session_state.rag_agent
    store = st.session_state.document_store

    with st.expander(f"📚 등록된 사내 문서 {len(store)}건 보기", expanded=False):
        for d in store.all():
            st.markdown(f"**[`{d.doc_id}`] {d.title}** · tags: {d.tags}")
            st.code(d.body, language=None)

    st.divider()

    st.markdown("**🤖 자연어로 질문하기**")
    question = st.text_input(
        "예: CVD-07에서 진공 누설이 의심되는데 대응 절차는?",
        value="CVD-07 진공 인터락 대응 방법을 알려주세요",
        key="y3_question",
    )
    if st.button("🔎 RAG 답변 생성", key="y3_ask"):
        result = rag.ask(question, k=3)
        st.markdown("**답변**")
        st.text(result["answer"])
        st.markdown("**참조 문서**")
        st.dataframe(
            pd.DataFrame([{
                "doc_id": s["doc_id"],
                "title": s["title"],
                "관련도": f"{s['score']:.3f}",
            } for s in result["sources"]]),
            hide_index=True, use_container_width=True,
        )

    st.divider()

    dashboard_history = [h for h in history if h.get("source") == "manual"]
    if dashboard_history and st.button("🧠 최신 진단에 대한 RAG 설명 생성", key="y3_explain_latest"):
        latest = dashboard_history[-1]
        result = rag.explain_event(latest["diagnosis"], latest["event"])
        st.markdown("**자동 생성된 질문**")
        st.code(result["question"], language=None)
        st.markdown("**RAG 답변**")
        st.text(result["answer"])


# ============================================================================
# Year 4 — Federated In-Context Learning
# ============================================================================

def render_y4(agent: InterlockAgent, history: list):
    st.markdown("### 4차년도 — Federated In-Context Continual Learning")
    st.caption("`interlock.extensions.y4_ficl` · 다중 사이트 로컬 학습 + 주기적 통계 통합")

    net: FederatedNetwork = st.session_state.federated_network

    st.markdown("**연합 사이트 현황 (가상 3개 사이트)**")
    rows = []
    for s in net.all_sites():
        h = s.agent.health()
        rows.append({
            "site_id": s.site_id,
            "events_processed": s.events_processed,
            "rolling_accuracy": f"{h['rolling_accuracy']:.1%}",
            "context_window": len(s.context),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.metric("글로벌 평균 정확도", f"{net.global_accuracy():.1%}")

    st.divider()

    st.markdown("**🔄 Sync round — 사이트 간 통계 통합 (FedAvg-like)**")
    if st.button("📡 Sync 실행", key="y4_sync"):
        result = net.sync_round()
        if result["synced"]:
            st.success(
                f"✅ {result['sites']}개 사이트 동기화 완료 — "
                f"통계 키 {result['stat_keys']}건 병합 "
                f"(총 누적 이벤트 {result['total_events']}건)"
            )
        else:
            st.warning(f"⚠️ {result.get('reason', '실패')}")

    st.divider()

    st.markdown("**🪟 In-Context Window — 최근 k-shot 예측**")
    dashboard_history = [h for h in history if h.get("source") == "manual"]
    if not dashboard_history:
        st.caption("(Diagnose 탭에서 이벤트를 진단해야 표시됩니다)")
        return

    latest = dashboard_history[-1]
    site = net.all_sites()[0]  # demo with first site
    v, conf = site.context.k_shot_predict(latest["event"], k=5)
    c1, c2, c3 = st.columns(3)
    c1.metric("Context 크기", len(site.context))
    c2.metric("k-shot verdict", v.value)
    c3.metric("Confidence", f"{conf:.1%}")
    st.caption(
        "k-NN 기반 In-Context Learning: 모델 재학습 없이 최근 N개 라벨 예시로 즉시 추론. "
        "신규 패턴 적응에 강함."
    )


# ============================================================================
# Year 5 — Meta-learning + cross-equipment transfer
# ============================================================================

def render_y5(agent: InterlockAgent, history: list):
    st.markdown("### 5차년도 — 메타학습 기반 횡·종 전개")
    st.caption("`interlock.extensions.y5_meta` · 신규 설비 등록 시 유사 설비로부터 자동 부트스트랩")

    meta: MetaLearner = st.session_state.meta_learner

    st.markdown("**현재 설비 유사도 매트릭스**")
    matrix = meta.similarity_matrix()
    eqs = [e.equipment_id for e in agent.registry.all()]
    rows = []
    for a in eqs:
        row = {"설비": a}
        for b in eqs:
            row[b] = matrix.get((a, b), 0.0)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("score 1.0 = 동일, ~0.7+ = 횡전개 적합, ~0.3 = 약한 관련성")

    st.divider()

    st.markdown("**🚀 신규 설비 등록 + 자동 transfer**")
    with st.form("y5_new_equipment"):
        new_id = st.text_input("신규 설비 ID", value="ETCH-99")
        new_tool = st.selectbox("Tool type", ["etcher", "cvd", "litho", "implanter"])
        st.caption("센서는 ETCH-01의 5개 센서를 자동 사용합니다 (데모용)")
        scale = st.slider("Transfer scale (낮을수록 로컬 학습 가중치 ↑)", 0.1, 1.0, 0.5)
        submitted = st.form_submit_button("등록 + 자동 전이")
        if submitted:
            template = agent.registry.get("ETCH-01") or list(agent.registry.all())[0]
            new_spec = EquipmentSpec(
                equipment_id=new_id,
                tool_type=new_tool,
                sensor_specs=template.sensor_specs,
            )
            record = meta.register_with_transfer(new_spec, top_k=2, scale=scale)
            if record.stat_keys_added > 0:
                st.success(
                    f"✅ `{new_id}` 등록 완료. "
                    f"통계 키 {record.stat_keys_added}건이 다음 설비에서 전이됨:"
                )
                for sim, donor_id in record.donors:
                    st.markdown(f"  · `{donor_id}` (유사도 {sim:.3f})")
            else:
                st.warning("⚠️ 전이 실패 (donor가 없거나 공유 센서가 없음)")

    if meta.transfer_history():
        st.markdown("**전이 이력**")
        rows = []
        for r in meta.transfer_history():
            donor_str = ", ".join(f"{d}({s:.2f})" for s, d in r.donors) or "—"
            rows.append({
                "target": r.target_equipment_id,
                "donors": donor_str,
                "stat_keys": r.stat_keys_added,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ============================================================================
# Main entry — page_roadmap
# ============================================================================

def page_roadmap(agent: InterlockAgent):
    history = st.session_state.get("history", [])
    init_roadmap_state(agent, history)

    st.subheader("🗺️ 5개년 연구 로드맵")
    st.markdown(
        "삼성전자 연구 과제 *AI 에이전트 기반 반도체 공정 인터락 분석 자동화* "
        "(2025.10 - 2030.09)의 각 연도별 핵심 기술을 프레임워크 내에 프로토타입으로 구현했습니다."
    )

    y_tabs = st.tabs([
        "1차년도 (불균형)",
        "2차년도 (Transformer XAI)",
        "3차년도 (RAG+LLM)",
        "4차년도 (FICL)",
        "5차년도 (메타학습)",
    ])
    with y_tabs[0]:
        render_y1(agent, history)
    with y_tabs[1]:
        render_y2(agent, history)
    with y_tabs[2]:
        render_y3(agent, history)
    with y_tabs[3]:
        render_y4(agent, history)
    with y_tabs[4]:
        render_y5(agent, history)

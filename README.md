# Semicon — Interlock Analysis Framework

> AI 에이전트 기반 반도체 공정 인터락 분석 자동화 및 지속 학습형 프레임워크 (연구 프로토타입)

반도체 공정에서 발생한 인터락 알람의 **진위(genuine vs nuisance)** 를 판별하고, 그 판단 근거를 자연어로 설명하며, 엔지니어 피드백을 받아 **지속적으로 학습**하는 에이전트 프레임워크입니다.

- 연구기간: 2025.10 - 2030.09 (5개년)
- 지원기관: 삼성전자

---

## 핵심 기능

| 요건 | 컴포넌트 |
|---|---|
| 고정밀 진위 판별 | `RuleBasedClassifier` + `StatisticalClassifier`의 `EnsembleClassifier` |
| 설명가능성 (XAI) | `Explainer` — 발화한 규칙 + 상위 σ-편차 센서를 자연어로 |
| 지식기반 추론 | `KnowledgeBase` + `Rule` / `CallableRule` |
| 신규 설비 적응 | `EquipmentRegistry.register()` — 런타임 등록 |
| 지속 학습 | `StatisticalClassifier.observe()` (Welford 온라인 업데이트) + `DriftMonitor` |

---

## 프로젝트 구조

```
semicon/
├── interlock/                  # 메인 패키지
│   ├── __init__.py             # public API re-export
│   ├── domain.py               # Verdict, Event, Diagnosis, Feedback
│   ├── equipment.py            # SensorSpec, EquipmentSpec, Registry
│   ├── knowledge/              # 지식베이스 서브패키지
│   │   ├── rules.py            # Rule / CallableRule
│   │   └── base.py             # KnowledgeBase
│   ├── classifiers/            # 분류기 서브패키지
│   │   ├── base.py             # Classifier ABC + helpers
│   │   ├── rule_based.py
│   │   ├── statistical.py      # Online Naive Bayes
│   │   └── ensemble.py
│   ├── explainer.py            # XAI 자연어 설명기
│   ├── learning.py             # DriftMonitor
│   └── agent.py                # InterlockAgent (오케스트레이터)
├── tests/                      # unittest 기반 단위 테스트
│   ├── test_knowledge.py
│   ├── test_classifiers.py
│   ├── test_drift.py
│   └── test_agent.py
├── .github/workflows/ci.yml    # push/PR 시 자동 테스트
├── demo.py                     # 종단간 시연 (Phase 1~3)
├── pyproject.toml              # 패키지 메타데이터
├── .gitignore
└── README.md
```

---

## 설치 및 실행

### 요구 환경
- Python 3.9 이상
- 외부 의존성 없음 (표준 라이브러리만 사용)

### 실행

```bash
# 데모 실행
python demo.py

# 테스트 실행
python -m unittest discover tests -v
```

### 패키지로 설치 (선택)

```bash
pip install -e .
```

---

## 사용 예시

```python
from interlock import (
    InterlockAgent, EquipmentRegistry, EquipmentSpec, SensorSpec,
    KnowledgeBase, CallableRule,
    EnsembleClassifier, RuleBasedClassifier, StatisticalClassifier,
    InterlockEvent, SensorReading, Feedback, Verdict,
)

# 1) 설비 등록
registry = EquipmentRegistry()
registry.register(EquipmentSpec(
    equipment_id="ETCH-01", tool_type="etcher",
    sensor_specs={
        "chamber_pressure": SensorSpec("chamber_pressure", 10.0, 1.0, 0.0, 20.0),
    },
))

# 2) 지식베이스 구성
kb = KnowledgeBase()
kb.add(CallableRule(
    rule_id="R-PRESS",
    description="hard_max 초과 = genuine",
    interlock_codes=("PRESS_HIGH",),
    rule_func=lambda e, eq: (
        (Verdict.GENUINE, "over limit") if e.sensor("chamber_pressure") > 20 else (None, "")
    ),
))

# 3) 에이전트 생성
agent = InterlockAgent(registry, kb, EnsembleClassifier([
    (RuleBasedClassifier(), 1.0),
    (StatisticalClassifier(), 1.0),
]))

# 4) 진단
event = InterlockEvent(
    event_id="EV-001", equipment_id="ETCH-01",
    recipe_step="MAIN", timestamp=0.0, interlock_code="PRESS_HIGH",
    sensors=(SensorReading("chamber_pressure", 25.0),),
)
diag = agent.diagnose(event)
print(diag.explanation.summary)
# → "Interlock PRESS_HIGH on ETCH-01 judged GENUINE. ... Confidence: 100.0%."

# 5) 엔지니어 피드백으로 지속 학습
agent.observe_feedback(Feedback(event_id="EV-001", true_verdict=Verdict.GENUINE))
```

---

## 확장 포인트 (5개년 연구 로드맵)

| 영역 | 확장 방향 |
|---|---|
| 고정밀화 | `Classifier` 인터페이스 유지하며 GNN / 시계열 / LLM 기반 분류기 추가 |
| 지식베이스 | SECS/GEM 알람, 레시피 DSL, OWL 온톨로지 로더로 `KnowledgeBase` 확장 |
| 에이전트화 | 외부 도구(SPC, FDC, 메인터넌스 로그) 호출 단계 도입 — ReAct/Plan-and-Execute |
| 설명가능성 | SHAP/LIME 또는 LLM 기반 설명으로 `Explainer` 교체 |
| 운영 | `DriftMonitor` 시그널로 자동 재학습 파이프라인 트리거, 모델 버전 관리 |
| 평가 | 실제 사내 라벨링 데이터로 분류기별 precision/recall, 설명 충실도 측정 |

---

## 라이선스

연구 프로젝트 내부 사용용 (proprietary).

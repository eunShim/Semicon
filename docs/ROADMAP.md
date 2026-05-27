# 5-Year Research Roadmap

> **AI 에이전트 기반 반도체 공정 인터락 분석 자동화 및 지속 학습형 프레임워크**
> 연구 기간: 2025.10 - 2030.09 · 지원: 삼성전자

본 저장소는 위 연구의 5개년 로드맵을 단계별로 동작하는 프로토타입으로 구현합니다. 각 연도의 핵심 기술은 `interlock/extensions/y{N}_*/` 하위 패키지로 모듈화되어 있고, 대시보드의 `🗺️ Roadmap` 탭에서 시연됩니다.

---

## Phase 1 — 고정밀 이상탐지 기반 인터락 판단 및 설명가능성 확보 (1~3차년도)

### 1차년도: 데이터 불균형 상황을 고려한 고정밀 인터락 판단 모델 개발
**모듈**: [interlock/extensions/y1_imbalanced/](../interlock/extensions/y1_imbalanced/)

| 컴포넌트 | 파일 | 역할 |
|---|---|---|
| `smote_like_oversample` | [oversampler.py](../interlock/extensions/y1_imbalanced/oversampler.py) | SMOTE-style 합성 minority 샘플링 (이웃 보간) |
| `WeightedStatisticalClassifier` | [weighted_classifier.py](../interlock/extensions/y1_imbalanced/weighted_classifier.py) | Class-weighted Naive Bayes (minority recall ↑) |
| `IsolationAnomalyScorer` | [anomaly_score.py](../interlock/extensions/y1_imbalanced/anomaly_score.py) | Label-free anomaly score (정상 데이터만으로 학습) |
| `CorrelationMonitor` | [correlation.py](../interlock/extensions/y1_imbalanced/correlation.py) | 센서 간 연관성 불일치 분석 (joint distribution drift) |

**프로덕션 확장**: PyTorch + scikit-learn imbalanced-learn으로 대체, GPU에서 대규모 데이터 학습.

### 2차년도: 인터락 특화 Transformer 기반 XAI 기술 개발
**모듈**: [interlock/extensions/y2_transformer_xai/](../interlock/extensions/y2_transformer_xai/)

| 컴포넌트 | 파일 | 역할 |
|---|---|---|
| `scaled_dot_product_attention` | [attention.py](../interlock/extensions/y2_transformer_xai/attention.py) | Pure-Python self-attention (의존성 0) |
| `AttentionClassifier` | [transformer_classifier.py](../interlock/extensions/y2_transformer_xai/transformer_classifier.py) | 센서별 attention + 기존 분류기 wrap |
| `AttentionExplainer` | [attention_explainer.py](../interlock/extensions/y2_transformer_xai/attention_explainer.py) | Attention 가중치 → 자연어 XAI |

**프로덕션 확장**: HuggingFace Transformers BertForSequenceClassification, attention rollout, integrated gradients.

### 3차년도: 반도체 도메인 RAG 구축 및 LLM 미세조정
**모듈**: [interlock/extensions/y3_rag/](../interlock/extensions/y3_rag/)

| 컴포넌트 | 파일 | 역할 |
|---|---|---|
| `DocumentStore` | [document_store.py](../interlock/extensions/y3_rag/document_store.py) | SOP / 매뉴얼 / 트러블슈팅 가이드 in-memory store |
| `TFIDFRetriever` | [retriever.py](../interlock/extensions/y3_rag/retriever.py) | TF-IDF 코사인 검색 |
| `MockLLM` / `LLMInterface` | [mock_llm.py](../interlock/extensions/y3_rag/mock_llm.py) | 템플릿 기반 응답 (실제 LLM 교체용 ABC 포함) |
| `RAGAgent` | [rag_agent.py](../interlock/extensions/y3_rag/rag_agent.py) | Retriever + LLM 오케스트레이션 |

**프로덕션 확장**: Embedding 모델 (sentence-transformers) + 벡터 DB (Chroma, Pinecone) + 사내 LLM fine-tuning (LoRA / QLoRA).

---

## Phase 2 — 인터락 판단 프레임워크 일반화 및 횡·종 전개 (4~5차년도)

### 4차년도: FICL 기반 지속 학습 모델 개발
**모듈**: [interlock/extensions/y4_ficl/](../interlock/extensions/y4_ficl/)

| 컴포넌트 | 파일 | 역할 |
|---|---|---|
| `FederatedAgent` / `FederatedNetwork` | [federated.py](../interlock/extensions/y4_ficl/federated.py) | 다중 사이트 시뮬레이션 + sync round |
| `fedavg_statistical` | [aggregator.py](../interlock/extensions/y4_ficl/aggregator.py) | Welford parallel-merge로 통계 통합 |
| `ContextWindow` | [context_window.py](../interlock/extensions/y4_ficl/context_window.py) | k-NN ICL — 모델 재학습 없이 즉시 적응 |

**프로덕션 확장**: PySyft / Flower 같은 federated learning 프레임워크, 차분 프라이버시.

### 5차년도: 메타학습 기반 횡·종 전개 프레임워크
**모듈**: [interlock/extensions/y5_meta/](../interlock/extensions/y5_meta/)

| 컴포넌트 | 파일 | 역할 |
|---|---|---|
| `EquipmentSimilarity` | [similarity.py](../interlock/extensions/y5_meta/similarity.py) | Tool type + sensor Jaccard + spec proximity |
| `TransferAdapter` | [transfer.py](../interlock/extensions/y5_meta/transfer.py) | 신규 설비 → 유사 설비 통계 자동 부트스트랩 |
| `MetaLearner` | [meta_learner.py](../interlock/extensions/y5_meta/meta_learner.py) | Similarity + Transfer 오케스트레이터 + 이력 |

**프로덕션 확장**: MAML / Reptile 같은 진짜 메타학습, 그래프 기반 도구 유사도.

---

## 코드 구조

```
semicon/
├── interlock/                          # 코어 프레임워크
│   ├── domain.py, equipment.py, knowledge/, classifiers/
│   ├── explainer.py, learning.py, agent.py
│   └── extensions/                     # 5개년 로드맵 ★
│       ├── y1_imbalanced/
│       ├── y2_transformer_xai/
│       ├── y3_rag/
│       ├── y4_ficl/
│       └── y5_meta/
├── tests/
│   ├── test_*.py                       # 코어 (17건)
│   └── extensions/test_y*.py           # 로드맵 (25건)
├── dashboard.py                        # Streamlit 엔트리 (5 탭)
├── dashboard_pages.py                  # Overview / Diagnose (XAI) / History / Knowledge
├── dashboard_xai.py                    # XAI 헬퍼 함수
├── dashboard_roadmap.py                # 🗺️ Roadmap 탭 — 5개년 데모 ★
└── docs/ROADMAP.md                     # 본 문서
```

---

## 실행

```bash
# 데모 (콘솔)
python demo.py

# 테스트 전체
python -m unittest discover tests -v       # 42건

# 대시보드
pip install -e ".[dashboard]"
streamlit run dashboard.py
```

대시보드에서 **🗺️ Roadmap** 탭을 열면 1~5차년도 각 기술을 인터랙티브하게 시연할 수 있습니다:

- **1차년도**: 현재 데이터의 불균형 비율 확인 → SMOTE 실행 → 이상탐지 score / 연관성 불일치 점수
- **2차년도**: 최근 진단에 대한 self-attention 시각화
- **3차년도**: 사내 문서 검색 + RAG 답변 생성
- **4차년도**: 3개 가상 사이트의 federated sync 실행
- **5차년도**: 신규 설비 등록 시 유사 설비로부터 자동 transfer

---

## 본 프로토타입의 한계 (실제 연구에서 보완)

| 항목 | 본 구현 | 프로덕션 시 추가 작업 |
|---|---|---|
| 학습 데이터 규모 | 합성 80건 + UI 입력 | 사내 수년치 인터락 로그 (수백만 건) |
| 모델 크기 | Pure Python, 의존성 0 | PyTorch, GPU, 분산 학습 |
| LLM | Mock 템플릿 | 실제 LLM API 호출 (Claude/GPT) + 사내 fine-tuning |
| 메타학습 | Heuristic similarity | MAML/Reptile 그라디언트 메타학습 |
| Federated | 단일 프로세스 시뮬레이션 | 다중 노드 + 차분 프라이버시 + secure aggregation |
| 검증 | 합성 데이터 단위 테스트 | 사내 라벨링 데이터 K-fold + A/B 테스트 |

각 모듈의 **인터페이스**는 이미 프로덕션 등급으로 설계되어 있어, 위 항목들의 교체는 모듈 내부 구현 교체로 끝납니다.

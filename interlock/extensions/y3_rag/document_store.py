"""Domain knowledge documents: SOPs, equipment manuals, troubleshooting guides."""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    title: str
    body: str
    tags: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class DocumentStore:
    """In-memory document store. Production swap: vector DB (Chroma, Weaviate)."""

    def __init__(self):
        self._docs: dict = {}

    def add(self, doc: Document):
        self._docs[doc.doc_id] = doc

    def get(self, doc_id: str):
        return self._docs.get(doc_id)

    def all(self) -> list:
        return list(self._docs.values())

    def by_tag(self, tag: str) -> list:
        return [d for d in self._docs.values() if tag in d.tags]

    def __len__(self) -> int:
        return len(self._docs)


def seed_demo_docs(store: DocumentStore):
    """Seed with realistic-sounding fab SOPs for demo / testing."""
    store.add(Document(
        doc_id="SOP-IF-023",
        title="압력 인터락 대응 절차",
        body="""§2.1.3 챔버 압력이 hard_max(설비별 상이) 초과 시 PRESS_HIGH 인터락 트립.
대응: 1) RF 출력 즉시 차단 (≤2s) 2) 가스 라인 격리 3) 챔버 압력 안정화 후 잔류 가스 배기.
이 인터락은 통상 진성(genuine)으로 판단되나, 측정 노이즈 확인 후 재진입 가능.""",
        tags=["pressure", "interlock", "etcher"],
        metadata={"section": "2.1.3", "rev": "B"},
    ))
    store.add(Document(
        doc_id="SOP-IF-041",
        title="온도 이상 인터락 (TEMP_OOR) 대응",
        body="""§3.2 챔버 온도가 nominal ±4σ를 벗어나면 TEMP_OOR 트립.
원인: heater 제어 실패, TC 단선, 챔버 손상.
조치: 30초 내 안정화 → nuisance. 5분 이상 회복 안 됨 → genuine, PM 호출.""",
        tags=["temperature", "interlock"],
    ))
    store.add(Document(
        doc_id="SOP-IF-058",
        title="진공 누설(VAC_LEAK) — CVD 전용",
        body="""§1.7 진공도 hard_max 초과 = VAC_LEAK. CVD 챔버에 한정.
원인: O-ring 열화, 게이트 밸브 손상, 챔버 균열.
대응: 즉시 가스 차단, He leak check 수행. 누설률 > 1e-6 Torr·L/s → 진성, 챔버 분해 정비.""",
        tags=["vacuum", "interlock", "cvd"],
    ))
    store.add(Document(
        doc_id="SOP-IF-099",
        title="습도 인터락(HUMID_HIGH) 의사양성 사례",
        body="""§5.1 클린룸 습도 hard_max 초과는 PCW 코일 결로 또는 외기 침투 시 발생.
주의: 우천 직후 nuisance율 30% 이상. 1시간 내 자연 회복되면 nuisance로 분류.
1시간 초과 또는 동시에 PRESS_HIGH 발생 시 genuine.""",
        tags=["humidity", "interlock", "nuisance"],
    ))
    store.add(Document(
        doc_id="EQ-CVD-07-MAN",
        title="CVD-07 운영 매뉴얼 발췌",
        body="""챔버 압력 nominal 2.0 Torr ± 0.2. 정상 범위 [0.0, 5.0]. 5.0 초과 시 인터락.
온도 nominal 450°C ± 10. 진공도 5.0 mTorr 기준, 10.0 초과 시 누설.
※ 신규 설비라 stat 모델 콜드스타트. ETCH-01 데이터 transfer 권장 (Y5 모듈 참고).""",
        tags=["equipment", "cvd", "CVD-07"],
    ))
    store.add(Document(
        doc_id="KB-CORR-001",
        title="센서 간 연관성 정상 패턴",
        body="""정상 가동 시 chamber_pressure 상승 → gas_flow 자동 보정 (반비례).
이 관계가 깨지면 (둘 다 상승 또는 무관) MFC 또는 throttle valve 이상 의심.
연관성 불일치 분석(Y1 모듈)이 이 패턴을 자동 감지.""",
        tags=["correlation", "diagnostics"],
    ))

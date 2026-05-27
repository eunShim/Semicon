"""5-year research roadmap extensions.

Each subpackage corresponds to a roadmap year:

- y1_imbalanced: Year 1 — high-precision verdict under class imbalance
- y2_transformer_xai: Year 2 — attention-based classifier + per-sensor XAI
- y3_rag: Year 3 — domain RAG + LLM responder
- y4_ficl: Year 4 — federated in-context continual learning
- y5_meta: Year 5 — meta-learning + cross-equipment/step transfer

All modules are working prototypes with clean interfaces ready to swap with
production implementations (PyTorch, real LLM APIs, etc.) in later phases.
"""

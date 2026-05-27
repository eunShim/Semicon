"""Pure-Python scaled dot-product self-attention.

Production Year 2 deliverable uses a real Transformer (BERT-style). This
prototype implements the same input/output interface using only stdlib so the
research framework can demo attention-based per-sensor XAI without GPU deps.

Math:
    Attention(Q, K, V) = softmax(Q Kᵀ / √d) V

Here Q = K = V = sensor feature matrix [n_sensors × d_model], where each row
is the sensor's contextual feature (we use a small learnable embedding × the
z-score scalar as the feature vector).
"""

from __future__ import annotations
import math


def softmax(xs: list) -> list:
    m = max(xs) if xs else 0.0
    es = [math.exp(x - m) for x in xs]
    s = sum(es) or 1.0
    return [e / s for e in es]


def matmul(a: list, b: list) -> list:
    """a: [n × k], b: [k × m] → [n × m]."""
    if not a or not b:
        return []
    n, k = len(a), len(a[0])
    m = len(b[0])
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for kk in range(k):
                s += a[i][kk] * b[kk][j]
            out[i][j] = s
    return out


def transpose(a: list) -> list:
    if not a:
        return []
    return [list(row) for row in zip(*a)]


def scaled_dot_product_attention(Q: list, K: list, V: list) -> tuple:
    """Returns (output, attention_weights).

    Q, K, V: [n × d] matrices. output: [n × d]. attention: [n × n].
    """
    if not Q:
        return [], []
    d = len(Q[0])
    scale = math.sqrt(d) if d > 0 else 1.0

    # scores = Q · Kᵀ / √d
    KT = transpose(K)
    scores = matmul(Q, KT)
    for i in range(len(scores)):
        for j in range(len(scores[0])):
            scores[i][j] /= scale

    # softmax per row
    attn = [softmax(row) for row in scores]

    # output = attn · V
    out = matmul(attn, V)
    return out, attn

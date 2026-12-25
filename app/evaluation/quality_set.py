"""A small, fixed evaluation set for the CI quality gate.

Eight short documents and eight questions with reference answers and the IDs of the passages
that hold the answer. It is deliberately tiny so it runs in seconds on every push; Day 28 adds a
larger representative set for RAGAS with model judges.
"""

CORPUS: dict[str, str] = {
    "refunds": "Refunds above 500 USD are approved by the finance lead. Smaller refunds are approved by a team lead.",
    "ledger": "Every refund is logged in the ledger within two days. The ledger is audited each quarter by an external firm.",
    "qdrant": "Qdrant listens on port 6333 for HTTP and port 6334 for gRPC. It stores vectors with payloads.",
    "fusion": "Reciprocal Rank Fusion combines ranked lists by summing one over sixty plus each rank.",
    "rerank": "The cross-encoder reranker scores at most thirty fused candidates to bound latency.",
    "holidays": "Employees receive twenty days of paid holiday per year. Unused days expire in March.",
    "laptops": "New employees receive a laptop on their first day. Laptops are replaced every three years.",
    "parking": "Parking is free on Fridays. On other days the garage charges five dollars.",
}

CASES: list[dict] = [
    {"question": "Who approves refunds above 500 USD?",
     "reference": "Refunds above 500 USD are approved by the finance lead.", "relevant": ["refunds"]},
    {"question": "How often is the refund ledger audited?",
     "reference": "The ledger is audited each quarter by an external firm.", "relevant": ["ledger"]},
    {"question": "Which port does Qdrant use for HTTP?",
     "reference": "Qdrant listens on port 6333 for HTTP.", "relevant": ["qdrant"]},
    {"question": "How does Reciprocal Rank Fusion combine ranked lists?",
     "reference": "Reciprocal Rank Fusion combines ranked lists by summing one over sixty plus each rank.",
     "relevant": ["fusion"]},
    {"question": "How many candidates does the cross-encoder reranker score?",
     "reference": "The cross-encoder reranker scores at most thirty fused candidates.", "relevant": ["rerank"]},
    {"question": "How many days of paid holiday do employees receive?",
     "reference": "Employees receive twenty days of paid holiday per year.", "relevant": ["holidays"]},
    {"question": "When are laptops replaced?",
     "reference": "Laptops are replaced every three years.", "relevant": ["laptops"]},
    {"question": "Is parking free on Fridays?",
     "reference": "Parking is free on Fridays.", "relevant": ["parking"]},
]

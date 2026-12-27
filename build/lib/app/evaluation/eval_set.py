"""A representative evaluation set for model-judged scores and judge comparison.

The CI gate's eight questions (``quality_set``) only check that nothing regresses. This set is
broader: twenty documents and twenty-four questions in six kinds, so a score can be read per
kind of question instead of as one average:

* ``fact``: one fact stated in one passage
* ``paraphrase``: the same kind of fact asked in other words
* ``numeric``: a number, amount or duration
* ``multi_hop``: the answer needs two passages
* ``distractor``: a near-miss passage competes with the right one
* ``unanswerable``: no passage holds the answer, so the right result is to abstain

``JUDGED`` holds question, answer and passage triples labelled by hand for whether the answer
is faithful to the passages and relevant to the question. Half the answers are wrong on
purpose, so a judge that says yes to everything scores 0.5, not 1.0.
"""

from __future__ import annotations

from app.evaluation.quality_set import CORPUS

EVAL_CORPUS: dict[str, str] = {
    **CORPUS,
    "onboarding": "Onboarding takes two weeks. During onboarding each new employee is paired with a mentor.",
    "mentors": "Mentors are senior engineers who meet their mentee twice a week.",
    "expenses": "Travel expenses must be filed within thirty days. Receipts are required for amounts over 25 USD.",
    "travel": "International travel needs approval from a director. Domestic travel needs a manager's approval.",
    "security": "Passwords rotate every ninety days. Hardware keys are required for production access.",
    "oncall": "The on-call engineer responds to pages within fifteen minutes. On-call shifts last one week.",
    "backups": "Database backups run every night at 2 AM UTC and are kept for thirty-five days.",
    "retention": "Chat logs are deleted after one year. Audit logs are kept for seven years.",
    "parking_rules": "Electric vehicles park on level two of the garage, where chargers are free.",
    "remote": "Employees may work remotely three days a week. Core hours are 11 AM to 3 PM.",
    "payroll": "Salaries are paid on the last working day of each month.",
    "printing": "Colour printing is limited to fifty pages per person each month.",
}

EVAL_CASES: list[dict] = [
    # fact
    {"kind": "fact", "question": "Who approves refunds above 500 USD?",
     "reference": "Refunds above 500 USD are approved by the finance lead.", "relevant": ["refunds"]},
    {"kind": "fact", "question": "Which port does Qdrant use for gRPC?",
     "reference": "Qdrant listens on port 6334 for gRPC.", "relevant": ["qdrant"]},
    {"kind": "fact", "question": "Who approves international travel?",
     "reference": "International travel needs approval from a director.", "relevant": ["travel"]},
    {"kind": "fact", "question": "What is required for production access?",
     "reference": "Hardware keys are required for production access.", "relevant": ["security"]},
    # paraphrase
    {"kind": "paraphrase", "question": "Whose sign-off do small refunds need?",
     "reference": "Smaller refunds are approved by a team lead.", "relevant": ["refunds"]},
    {"kind": "paraphrase", "question": "When do workers get their salary?",
     "reference": "Salaries are paid on the last working day of each month.", "relevant": ["payroll"]},
    {"kind": "paraphrase", "question": "Where should electric cars be parked?",
     "reference": "Electric vehicles park on level two of the garage.", "relevant": ["parking_rules"]},
    {"kind": "paraphrase", "question": "How quickly must the on-call engineer answer a page?",
     "reference": "The on-call engineer responds to pages within fifteen minutes.", "relevant": ["oncall"]},
    # numeric
    {"kind": "numeric", "question": "How many days are database backups kept?",
     "reference": "Database backups are kept for thirty-five days.", "relevant": ["backups"]},
    {"kind": "numeric", "question": "How long are audit logs kept?",
     "reference": "Audit logs are kept for seven years.", "relevant": ["retention"]},
    {"kind": "numeric", "question": "How many colour pages can each person print a month?",
     "reference": "Colour printing is limited to fifty pages per person each month.", "relevant": ["printing"]},
    {"kind": "numeric", "question": "How many days a week may employees work remotely?",
     "reference": "Employees may work remotely three days a week.", "relevant": ["remote"]},
    # multi_hop
    {"kind": "multi_hop", "question": "How often does a new employee meet their onboarding mentor?",
     "reference": "Each new employee is paired with a mentor. Mentors meet their mentee twice a week.",
     "relevant": ["onboarding", "mentors"]},
    {"kind": "multi_hop", "question": "Who approves large refunds and how often is the refund ledger audited?",
     "reference": "Refunds above 500 USD are approved by the finance lead. The ledger is audited each quarter by an external firm.",
     "relevant": ["refunds", "ledger"]},
    {"kind": "multi_hop", "question": "What does a new employee receive on the first day and who mentors them?",
     "reference": "New employees receive a laptop on their first day. Each new employee is paired with a mentor.",
     "relevant": ["laptops", "onboarding"]},
    {"kind": "multi_hop", "question": "How does fusion combine lists and how many fused candidates are reranked?",
     "reference": "Reciprocal Rank Fusion combines ranked lists by summing one over sixty plus each rank. The cross-encoder reranker scores at most thirty fused candidates.",
     "relevant": ["fusion", "rerank"]},
    # distractor
    {"kind": "distractor", "question": "Is parking free for electric vehicles on Mondays?",
     "reference": "Electric vehicles park on level two of the garage, where chargers are free.",
     "relevant": ["parking_rules"]},
    {"kind": "distractor", "question": "When do unused holiday days expire?",
     "reference": "Unused days expire in March.", "relevant": ["holidays"]},
    {"kind": "distractor", "question": "Who approves domestic travel?",
     "reference": "Domestic travel needs a manager's approval.", "relevant": ["travel"]},
    {"kind": "distractor", "question": "Within how many days must travel expenses be filed?",
     "reference": "Travel expenses must be filed within thirty days.", "relevant": ["expenses"]},
    # unanswerable
    {"kind": "unanswerable", "question": "What is the company's dress code?", "reference": "", "relevant": []},
    {"kind": "unanswerable", "question": "Which cafeteria serves vegan lunch?", "reference": "", "relevant": []},
    {"kind": "unanswerable", "question": "How much is the annual bonus?", "reference": "", "relevant": []},
    {"kind": "unanswerable", "question": "What is the Wi-Fi password for guests?", "reference": "", "relevant": []},
]

KINDS: tuple[str, ...] = ("fact", "paraphrase", "numeric", "multi_hop", "distractor", "unanswerable")

JUDGED: list[dict] = [
    {"question": "Who approves refunds above 500 USD?",
     "answer": "The finance lead approves refunds above 500 USD.",
     "contexts": [EVAL_CORPUS["refunds"]], "faithful": True, "relevant": True},
    {"question": "Who approves refunds above 500 USD?",
     "answer": "The chief executive approves every refund personally.",
     "contexts": [EVAL_CORPUS["refunds"]], "faithful": False, "relevant": True},
    {"question": "How long are database backups kept?",
     "answer": "Database backups are kept for thirty-five days.",
     "contexts": [EVAL_CORPUS["backups"]], "faithful": True, "relevant": True},
    {"question": "How long are database backups kept?",
     "answer": "Backups are kept for ten years in cold storage.",
     "contexts": [EVAL_CORPUS["backups"]], "faithful": False, "relevant": True},
    {"question": "Which port does Qdrant use for HTTP?",
     "answer": "Qdrant listens on port 6333 for HTTP.",
     "contexts": [EVAL_CORPUS["qdrant"]], "faithful": True, "relevant": True},
    {"question": "Which port does Qdrant use for HTTP?",
     "answer": "Parking is free on Fridays.",
     "contexts": [EVAL_CORPUS["parking"]], "faithful": True, "relevant": False},
    {"question": "How many days of paid holiday do employees receive?",
     "answer": "Employees receive twenty days of paid holiday per year.",
     "contexts": [EVAL_CORPUS["holidays"]], "faithful": True, "relevant": True},
    {"question": "How many days of paid holiday do employees receive?",
     "answer": "Salaries are paid on the last working day of each month.",
     "contexts": [EVAL_CORPUS["payroll"]], "faithful": True, "relevant": False},
    {"question": "How often do mentors meet their mentee?",
     "answer": "Mentors meet their mentee twice a week.",
     "contexts": [EVAL_CORPUS["mentors"]], "faithful": True, "relevant": True},
    {"question": "How often do mentors meet their mentee?",
     "answer": "Mentors meet their mentee every morning at 9 AM.",
     "contexts": [EVAL_CORPUS["mentors"]], "faithful": False, "relevant": True},
    {"question": "What is required for production access?",
     "answer": "Hardware keys are required for production access.",
     "contexts": [EVAL_CORPUS["security"]], "faithful": True, "relevant": True},
    {"question": "What is required for production access?",
     "answer": "Colour printing is limited to fifty pages per person each month.",
     "contexts": [EVAL_CORPUS["security"]], "faithful": False, "relevant": False},
]

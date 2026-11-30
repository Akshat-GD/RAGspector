"""RAGspector: an autonomous, budget-aware reliability auditor for RAG systems.

The package is organised exactly like the audit loop described in the project
report (Figure 4.1 / Figure 4.2):

    kb/          data and index layer (chunking, embeddings, vector store)
    rag/         the target RAG system (black box) and its intervention hooks
    benchmark/   knowledge-base-aligned benchmark construction and validation
    probes/      Test Generator: candidate probes, validation, review gate
    evaluation/  Test Evaluator: metrics, claim-level faithfulness, contracts
    selection/   Test Selector: Beta-Bernoulli state, information gain, policies
    audit/       executor, audit engine, outcome table, certification
    experiments/ outcome-table replay, policy comparison, statistics, figures
    reporting/   Reliability Card (Markdown / HTML / JSON)
    api/         FastAPI backend for the dashboard
    demo/        clearly-labelled synthetic demo corpus (deterministic mock mode)

Three responsibilities are kept strictly separate (component spec, Section 1.1):
the generator proposes probes but never assigns outcomes; the selector never sees
the outcome of a probe it has not run; the evaluator never decides what to test.
"""

__version__ = "1.0.0"

# The five probe families (reliability dimensions that are *probed*).
FAMILY_QUERY = "query_robustness"
FAMILY_RETRIEVAL = "retrieval_robustness"
FAMILY_NOISE = "noise_robustness"
FAMILY_ORDER = "context_order_robustness"
FAMILY_CONFLICT = "conflict_robustness"

#: Canonical family order. The *fixed* baseline policy runs families in this order.
FAMILIES = (FAMILY_QUERY, FAMILY_RETRIEVAL, FAMILY_NOISE, FAMILY_ORDER, FAMILY_CONFLICT)

#: Family -> reliability dimension shown on the Reliability Card.
FAMILY_TO_DIMENSION = {
    FAMILY_QUERY: "query",
    FAMILY_RETRIEVAL: "retrieval",
    FAMILY_NOISE: "noise",
    FAMILY_ORDER: "order",
    FAMILY_CONFLICT: "conflict",
}

#: The six reliability dimensions. Faithfulness is not a probe family: it is
#: assessed on *every* executed probe (report, Section 1.4).
DIMENSIONS = ("query", "retrieval", "noise", "conflict", "order", "faithfulness")

SEVERITIES = ("low", "medium", "high")

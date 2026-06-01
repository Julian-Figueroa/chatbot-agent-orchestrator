from prometheus_client import Counter, Histogram, Gauge

graph_runs_total = Counter(
    "graph_runs_total",
    "Total number of graph invocations",
)

graph_run_duration = Histogram(
    "graph_run_duration_seconds",
    "End-to-end latency per graph run",
    buckets=[1, 5, 10, 20, 30, 60, 120],
)

sources_per_run = Histogram(
    "sources_per_run",
    "Number of sources collected per run",
    buckets=[0, 1, 3, 6, 9, 12],
)

confidence_score_gauge = Gauge(
    "confidence_score_last",
    "Confidence score of the most recent run",
)

node_duration = Histogram(
    "node_duration_seconds",
    "Latency per graph node",
    ["node_name"],
    buckets=[0.5, 1, 2, 5, 10, 20],
)

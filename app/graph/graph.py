from langgraph.graph import StateGraph, START, END
from app.graph.state import State
from app.graph.nodes import (
    investigator_node,
    evaluator_node,
    route_after_evaluation,
    writer_node,
)

# ---------------------------------------------------------------------------
# Research graph: investigator → evaluator → END
# Runs 3 parallel searches via asyncio.gather inside investigator_node.
# No checkpointer needed — returns full state to app layer.
# ---------------------------------------------------------------------------
research_builder = StateGraph(State)
research_builder.add_node("investigator", investigator_node)
research_builder.add_node("evaluator", evaluator_node)

research_builder.add_edge(START, "investigator")
research_builder.add_edge("investigator", "evaluator")
research_builder.add_edge("evaluator", END)

research_graph = research_builder.compile()

# ---------------------------------------------------------------------------
# Write graph: writer → END
# Receives full state (sources already populated) from app layer.
# ---------------------------------------------------------------------------
write_builder = StateGraph(State)
write_builder.add_node("writer", writer_node)
write_builder.add_edge(START, "writer")
write_builder.add_edge("writer", END)

write_graph = write_builder.compile()

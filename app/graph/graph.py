from langgraph.graph import StateGraph, START, END
from app.graph.state import State
from app.graph.nodes import investigator_node, writer_node

builder = StateGraph(State)

builder.add_node("investigator", investigator_node)
builder.add_node("writer", writer_node)

builder.add_edge(START, "investigator")
builder.add_edge("investigator", "writer")
builder.add_edge("writer", END)

graph = builder.compile()
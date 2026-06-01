from typing import List, Optional, TypedDict, Annotated
from langgraph.graph import add_messages


class SearchResult(TypedDict):
    url: str
    content: str
    title: str


class State(TypedDict):
    # Entrance
    topic: str
    # Internal flow
    sources: Annotated[List[SearchResult], lambda x, y: x + y]
    draft: Optional[str]
    confidence_score: Optional[float]
    approved: bool
    # Messages history (for Gradio)
    messages: Annotated[list, add_messages]

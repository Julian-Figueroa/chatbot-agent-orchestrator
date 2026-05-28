from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage
from app.graph.state import State
from app.tools.search import search_web
from app.config import settings

llm = ChatOpenAI(
    model=settings.llm_model,
    temperature=0,
    api_key=settings.openai_api_key  # ← explícitamente la key
)


def investigator_node(state: State) -> dict:
  """Fetch the sources about the topic"""
  topic = state["topic"]
  sources = search_web(topic, max_results=5)

  # Message for Gradio
  msg = AIMessage(content=f"🔍 Investigator: I've found {len(sources)} sources about '{topic}'")

  return {
    "sources": sources,
    "messages": [msg],
    "confidence_score": len(sources) / 5.0
  }

def writer_node(state: State) -> dict:
  """Generate a plan/resume based upon the sources"""
  if not state.get("sources"):
    return {"draft": "There is no enough sources to generate a plan."}
  
  context = "\n\n---\n\n".join([
        f"Source: {s['title']}\n{s['content'][:1500]}"
        for s in state["sources"][:3]
    ])
  
  prompt = f"""
Subject: {state['topic']}

Based on the following sources, create a STUDY PLAN or practical guide to master this topic in 4 weeks.

Be specific, and include resources and weekly assignments.

Sources:
{context}

Plan:
"""
  response = llm.invoke(prompt)
  return {
    "draft": response.content,
    "messages": [AIMessage(content=f"✍️ Writter: Ive generated a plan based on {len(state['sources'])} sources.")]
  }
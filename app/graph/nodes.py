import asyncio
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage
from langgraph.graph import END
from app.graph.state import State
from app.tools.search import search_web_async
from app.config import settings

llm = ChatOpenAI(
    model=settings.llm_model,
    temperature=0,
    api_key=settings.openai_api_key,
)

# ---------------------------------------------------------------------------
# Node 1: run 3 targeted searches in parallel with asyncio.gather
# ---------------------------------------------------------------------------

async def investigator_node(state: State) -> dict:
    topic = state["topic"]
    queries = [
        f"{topic} beginner guide",
        f"{topic} advanced techniques 2026",
        f"{topic} practical projects tutorial",
    ]
    batches = await asyncio.gather(*[search_web_async(q, max_results=3) for q in queries])
    for i, batch in enumerate(batches):
        print(f"   Batch {i}: {len(batch)} resultados")
    
    sources = [s for batch in batches for s in batch]
    
    if sources:
        print(f"   Ejemplo: {sources[0].get('title', 'sin título')[:50]}")
    
    msg = AIMessage(content=f"🔍 Researched '{topic}': {len(sources)} sources")
    return {"sources": sources, "messages": [msg]}

# ---------------------------------------------------------------------------
# Node 2: evaluate confidence and decide whether to proceed
# ---------------------------------------------------------------------------

MAX_EXPECTED_SOURCES = 9  # 3 queries × 3 results

def evaluator_node(state: State) -> dict:
    total = len(state.get("sources", []))
    score = round(total / MAX_EXPECTED_SOURCES, 2)
    msg = AIMessage(content=f"📊 Evaluator: {total} sources, confidence {score:.0%}")
    if score >= 0.4:
        return {"confidence_score": score, "approved": True, "messages": [msg]}
    return {
        "confidence_score": score,
        "approved": False,
        "draft": f"Not enough sources found (confidence: {score:.0%}). Try a more specific topic.",
        "messages": [msg],
    }


def route_after_evaluation(state: State) -> str:
    return "writer" if state.get("approved") else END


# ---------------------------------------------------------------------------
# Node 3: generate the study plan from accumulated sources
# ---------------------------------------------------------------------------

def writer_node(state: State) -> dict:
    if not state.get("sources"):
        return {"draft": "No sources available to generate a plan."}

    context = "\n\n---\n\n".join([
        f"Source: {s['title']}\n{s['content'][:1500]}"
        for s in state["sources"][:6]
    ])

    prompt = f"""Subject: {state['topic']}

Based on the following sources, create a STUDY PLAN or practical guide to master this topic in 4 weeks.
Be specific, and include resources and weekly assignments.

Sources:
{context}

Plan:"""

    response = llm.invoke(prompt)
    msg = AIMessage(content=f"✍️ Writer: generated a plan from {len(state['sources'])} sources.")
    return {"draft": response.content, "messages": [msg]}

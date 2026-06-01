import asyncio
import time
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
import gradio as gr

from app.graph.graph import research_graph, write_graph
from app.graph.state import State
from app.observability.metrics import (
    graph_runs_total,
    graph_run_duration,
    sources_per_run,
    confidence_score_gauge,
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Application-level session store — holds research state between the two phases
session_store: dict = {}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------------------
# Phase 1: run research graph, pause for human approval at app level
# ---------------------------------------------------------------------------

async def start_research(topic: str, session_id: str):
    graph_runs_total.inc()
    initial_state: State = {
        "topic": topic,
        "sources": [],
        "draft": None,
        "confidence_score": None,
        "approved": False,
        "messages": [],
    }
    t0 = time.time()
    try:
        result = await asyncio.wait_for(
            research_graph.ainvoke(initial_state),
            timeout=60.0,
        )
    except asyncio.TimeoutError:
        graph_run_duration.observe(time.time() - t0)
        return [], 0.0, "Research timed out. Please try again."

    graph_run_duration.observe(time.time() - t0)

    srcs = result.get("sources", [])
    score = result.get("confidence_score") or 0.0
    sources_per_run.observe(len(srcs))
    confidence_score_gauge.set(score)

    # Save full state so Phase 2 can continue from here
    session_store[session_id] = result

    if not result.get("approved"):
        return srcs, score, result.get("draft", "Not enough sources found.")

    return srcs, score, None  # None = graph is ready, waiting for user approval


# ---------------------------------------------------------------------------
# Phase 2: resume with writer after user clicks Approve
# ---------------------------------------------------------------------------

async def approve_and_continue(session_id: str) -> str:
    stored = session_store.get(session_id)
    if not stored:
        return "Session expired. Please search again."

    t0 = time.time()
    try:
        result = await asyncio.wait_for(
            write_graph.ainvoke(stored),
            timeout=60.0,
        )
    except asyncio.TimeoutError:
        graph_run_duration.observe(time.time() - t0)
        return "Plan generation timed out. Please try again."

    graph_run_duration.observe(time.time() - t0)
    return result.get("draft", "Could not generate plan.")


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="Agent Orchestrator - Study Planner") as demo:
    gr.Markdown("# Agent Orchestrator: AI Study Planner")
    gr.Markdown(
        "Enter a topic — agents search in parallel, then wait for your approval before writing the plan."
    )

    with gr.Row():
        topic_box = gr.Textbox(
            label="Topic",
            placeholder="How to learn LangGraph in 2026",
            scale=4,
        )
        search_btn = gr.Button("Search Sources", variant="primary", scale=1)

    sources_box = gr.Textbox(
        label="Sources Found", interactive=False, lines=8, visible=False
    )
    approve_btn = gr.Button(
        "Approve & Generate Plan", variant="primary", visible=False
    )
    output_box = gr.Textbox(
        label="Study Plan", interactive=False, lines=20, visible=False
    )

    session_state = gr.State("gradio")

    async def on_search(topic, session_id):
        srcs, score, early_result = await start_research(topic, session_id)

        if early_result is not None:
            preview = f"Confidence: {score:.0%}\n\n{early_result}"
            return (
                gr.update(value=preview, visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
            )

        preview = f"Confidence: {score:.0%} — {len(srcs)} sources found\n\n" + "\n".join(
            f"• {s['title']}\n  {s['url']}" for s in srcs
        )
        return (
            gr.update(value=preview, visible=True),
            gr.update(visible=True),
            gr.update(visible=False),
        )

    async def on_approve(session_id):
        plan = await approve_and_continue(session_id)
        return gr.update(value=plan, visible=True)

    search_btn.click(
        on_search,
        inputs=[topic_box, session_state],
        outputs=[sources_box, approve_btn, output_box],
    )
    approve_btn.click(
        on_approve,
        inputs=[session_state],
        outputs=[output_box],
    )

    gr.Examples(
        examples=[
            "How to learn LangGraph in 2026",
            "How to become a Forward Deployment Engineer in 2026",
            "RAG Best Practices in Production",
        ],
        inputs=topic_box,
    )


app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

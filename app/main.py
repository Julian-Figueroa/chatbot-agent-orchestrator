import asyncio
import time
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from prometheus_fastapi_instrumentator import Instrumentator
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
Instrumentator().instrument(app).expose(app)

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
        # result = await asyncio.wait_for(
        #     research_graph.ainvoke(initial_state),
        #     timeout=60.0,
        # )
        result = await research_graph.ainvoke(initial_state)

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
    else:
        return srcs, score, None  # None"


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

with gr.Blocks(title="Agent Orchestrator - Study Planner", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 Agent Orchestrator: AI Study Planner")
    gr.Markdown(
        "Enter a topic — agents search in parallel, then **review the sources** before approving the plan."
    )
    
    with gr.Row():
        topic_box = gr.Textbox(
            label="1. Enter your topic",
            placeholder="How to learn LangGraph in 2026",
            scale=4,
        )
        search_btn = gr.Button("2. Search Sources", variant="primary", scale=1)
    
    # Sección de fuentes (siempre visible, se llena cuando hay datos)
    gr.Markdown("### 📚 Sources Found")
    sources_box = gr.Markdown(
        value="_No sources yet. Click 'Search Sources' to begin._",
        visible=True,
    )
    
    # Barra de progreso (feedback visual)
    progress_status = gr.Markdown("", visible=False)
    
    with gr.Row():
        approve_btn = gr.Button(
            "3. Approve & Generate Plan", 
            variant="primary", 
            visible=False,
            interactive=True
        )
        regenerate_btn = gr.Button(
            "↻ Regenerate Plan", 
            variant="secondary", 
            visible=False,
            interactive=True
        )
    
    gr.Markdown("### 📄 Generated Plan")
    output_box = gr.Markdown(
        value="_Plan will appear here after approval._",
        visible=True,
        elem_id="output_box"
    )
    
    gr.Markdown("### 💡 Examples")
    gr.Examples(
        examples=[
            "How to learn LangGraph in 2026",
            "How to become a Forward Deployment Engineer in 2026",
            "RAG Best Practices in Production",
        ],
        inputs=topic_box,
    )
    
    session_state = gr.State("gradio")
    
    async def on_search(topic, session_id):
        # Mostrar progreso
        yield (
            gr.update(value="🔍 **Searching for sources...**", visible=True),  # progress
            gr.update(visible=False),  # approve_btn oculto
            gr.update(value="_Searching..._"),  # sources_box
            gr.update(visible=False),  # regenerate_btn
            gr.update(value="_Waiting for sources..._"),  # output_box
        )
        
        srcs, score, early_result = await start_research(topic, session_id)
        
        if early_result is not None:
            # Error o confianza baja
            yield (
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(value=f"❌ **Confidence: {score:.0%}**\n\n{early_result}"),
                gr.update(visible=False),
                gr.update(value="❌ Could not generate plan. Please try a different topic."),
            )
            return
        
        # Mostrar fuentes encontradas
        sources_text = f"**Confidence: {score:.0%}** — {len(srcs)} sources found\n\n"
        for s in srcs[:8]:  # Mostrar máximo 8 fuentes
            sources_text += f"• **{s['title']}**\n  `{s['url']}`\n\n"
        
        if len(srcs) > 8:
            sources_text += f"\n*... and {len(srcs) - 8} more sources.*"
        
        yield (
            gr.update(visible=False),  # ocultar progreso
            gr.update(visible=True),   # mostrar approve_btn
            gr.update(value=sources_text),  # mostrar fuentes
            gr.update(visible=True),   # mostrar regenerate_btn (opcional)
            gr.update(value="_Click 'Approve & Generate Plan' to create your study plan._"),
        )
    
    async def on_approve(session_id):
        # Mostrar feedback de que está generando
        yield gr.update(value="📝 **Generating your study plan...** (may take 10-20 seconds)")
        
        plan = await approve_and_continue(session_id)
        
        # Mostrar el plan formateado
        formatted_plan = f"## 📖 Your Study Plan\n\n{plan}"
        yield gr.update(value=formatted_plan)
    
    async def on_regenerate(session_id):
        # Regenerar el plan con las mismas fuentes
        yield gr.update(value="🔄 **Regenerating plan with same sources...**")
        
        stored = session_store.get(session_id, {})
        if not stored:
            yield gr.update(value="Session expired. Please search again.")
            return
        
        # Ejecutar writer graph nuevamente
        plan = await approve_and_continue(session_id)  # reutiliza la misma lógica
        yield gr.update(value=f"## 📖 Your Study Plan (Regenerated)\n\n{plan}")
    
    # Conectar eventos
    search_btn.click(
        on_search,
        inputs=[topic_box, session_state],
        outputs=[progress_status, approve_btn, sources_box, regenerate_btn, output_box],
    )
    approve_btn.click(
        on_approve,
        inputs=[session_state],
        outputs=[output_box],
    )
    regenerate_btn.click(
        on_regenerate,
        inputs=[session_state],
        outputs=[output_box],
    )

app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

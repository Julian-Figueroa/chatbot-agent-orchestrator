from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import gradio as gr
from app.graph.graph import graph
from app.graph.state import State

app = FastAPI()

app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_methods=["*"],
  allow_headers=["*"],
)

# Memory state (demo, later replace with checkpointer)
session_store = {}

async def run_agent(topic: str, session_id: str = "default"):
  """Execute the graph and return the final result"""
  if session_id not in session_store:
    session_store[session_id] = {"messages": []}

  initial_state: State = {
    "topic": topic,
    "sources": [],
    "draft": None,
    "confidence_score": None,
    "approved": False,
    "messages": [],
  }

  final_state = await graph.ainvoke(initial_state)
  session_store[session_id] = final_state

  # Extract only the messages to render in Gradio
  return final_state.get("draft", "Not able to generate a plan.")

async def gradio_chat(message: str, history: list):
  """Gradio wrapper"""
  result = await run_agent(message, session_id="gradio")
  return result

# Gradio interface
with gr.Blocks(title="Agent Orchestrator - Study Planner") as demo:
  gr.Markdown("# 🧠 Agent Orchestrator: AI Study Planner")
  gr.Markdown("Tell me a topic (e.g., 'Machine Learning for Beginners') and the agents will research and generate a plan.")

  chatbot = gr.ChatInterface(
  fn=gradio_chat,

  title="Planning Assistant",

  examples=[
  "How to Learn LangGraph in 2026",
  "DevOps Fundamentals for AI",
  "RAG Best Practices in Production"
  ]
)

# Montar Gradio en FastAPI
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
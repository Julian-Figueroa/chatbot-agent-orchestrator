# Agent Orchestrator — AI Study Planner

A multi-agent system built with LangGraph and FastAPI that researches a topic and generates a structured study plan. Part of a Forward Deployment Engineer learning project.

## Architecture

```
agent-orchestrator/
├── app/
│   ├── main.py              # FastAPI + Gradio entrypoint
│   ├── config.py            # Settings via pydantic-settings (.env)
│   ├── graph/
│   │   ├── state.py         # Shared TypedDict state
│   │   ├── nodes.py         # investigator_node, writer_node
│   │   └── graph.py         # LangGraph StateGraph definition
│   ├── tools/
│   │   └── search.py        # Tavily web search wrapper
│   └── ui/
│       └── gradio_app.py    # Gradio chat interface
├── requirements.txt
└── README.md
```

## Agent Flow

```
START → investigator_node → writer_node → END
```

- **investigator**: Searches the web via Tavily and collects sources.
- **writer**: Uses an LLM (GPT-4o-mini) to generate a 4-week study plan from those sources.

## Setup

```bash
cp .env.example .env   # fill in OPENAI_API_KEY and TAVILY_API_KEY
pip install -r requirements.txt
python3 -m app.main
```

Then open http://localhost:8000

## Environment Variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key |
| `TAVILY_API_KEY` | Tavily search API key |
| `LLM_MODEL` | Model name (default: `gpt-4o-mini`) |

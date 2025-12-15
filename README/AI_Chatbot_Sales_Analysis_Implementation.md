# AI Chatbot Sales Analysis - Agent Workflow & Project Structure

## Overview

This project implements a multi-agent AI system for sales data analysis, powered by LangChain, LangGraph, and FastAPI. The system orchestrates seven specialized agents to process user queries, map technical terms to business concepts, retrieve and analyze large datasets, and generate visualizations and business recommendations.

---

## Project Structure

```
chat_bot1/
│
├── Agents/
│   ├── orchestrator_agent.py         # Orchestrates agent workflow and routing
│   ├── query_understanding_agent.py  # NLU, entity extraction, intent classification
│   ├── ontology_agent.py             # Technical→business mapping, ontology embeddings
│   ├── data_agent.py                 # Azure Blob loader, chunking, embedding, FAISS index
│   ├── retrieval_agent.py            # Vector search, RAG pipeline
│   ├── reasoning_agent.py            # Analytics, trends, comparisons, math tools
│   ├── business_logic_agent.py       # Rules engine, compliance, recommendations
│   └── visualization_agent.py        # Table/chart generation (HTML, Plotly, Matplotlib)
│
├── main.py                          # FastAPI endpoints for chat, file upload, ontology upload
├── utils.py                         # Utility functions, config loading, Azure/OpenAI/Redis helpers
├── requirements.txt                 # Python dependencies
├── .env                             # Environment variables (API keys, Azure config)
└── README/
    └── AI_Chatbot_Sales_Analysis_Implementation.md  # This documentation
```

---

## Agent Workflow

### 1. OrchestratorAgent (`Agents/orchestrator_agent.py`)
- **Entry point for all queries.**
- Uses an LLM to route queries through a chain of up to 6 agents, based on query type and agent capabilities.
- Maintains session context, aggregates agent results, and assembles the final answer.

### 2. QueryUnderstandingAgent (`Agents/query_understanding_agent.py`)
- **Step 1: NLU**
- Extracts entities (e.g., "sales", "Q4", "stores") and classifies intent (trend analysis, comparison, retrieval, visualization).
- Generates instructions for downstream agents.

### 3. OntologyAgent (`Agents/ontology_agent.py`)
- **Step 2: Ontology Mapping**
- Maps technical terms to business-friendly terms using an uploaded ontology file (CSV/Excel).
- Creates embeddings for ontology rows using `sentence-transformers`.
- Performs semantic mapping for robust term conversion.

### 4. DataAgent (`Agents/data_agent.py`)
- **Step 3: Data Loading & Chunking**
- Loads large sales data files from Azure Blob Storage.
- Chunks the DataFrame (e.g., 100 rows per chunk), generates embeddings for each chunk, and stores them in a FAISS vector database for similarity search.

### 5. RetrievalAgent (`Agents/retrieval_agent.py`)
- **Step 4: Retrieval (RAG)**
- Performs semantic search over chunk embeddings to find relevant data.
- Reranks and filters results by relevance.

### 6. ReasoningAgent (`Agents/reasoning_agent.py`)
- **Step 5: Analytics & Reasoning**
- Analyzes retrieved data: calculates growth rates, finds top-N performers, compares periods, detects trends and anomalies.
- Generates insights and key metrics.

### 7. BusinessLogicAgent (`Agents/business_logic_agent.py`)
- **Step 6: Business Rules & Recommendations**
- Validates KPIs, checks policy compliance, generates actionable recommendations, and calculates risk scores.

### 8. VisualizationAgent (`Agents/visualization_agent.py`)
- **Step 7: Visualization**
- Generates HTML tables and charts (Plotly JSON, Matplotlib PNG) for chatbot/web UI.

---

## API Endpoints (`main.py`)

- `POST /chat`  
  → Accepts user query and session ID, returns orchestrated agent results and final answer.

- `POST /upload`  
  → Uploads a file to Azure Blob Storage via DataAgent.

- `POST /upload-ontology/`  
  → Uploads an ontology file, tables it, and creates embeddings for semantic mapping.

- `GET /status`  
  → Returns system status and available agents.

---

## Configuration (`utils.py` & `.env`)

- Loads API keys, Azure Blob config, and Redis config from `.env`.
- Provides helpers for encoding charts, DataFrame conversion, and Azure/Redis client creation.

---

## Data Flow Example

1. **User Query** → `/chat` endpoint
2. **OrchestratorAgent** routes to:
   - QueryUnderstandingAgent → OntologyAgent → DataAgent → RetrievalAgent → ReasoningAgent → BusinessLogicAgent → VisualizationAgent
3. **Each agent** processes its step, passing context/results to the next.
4. **Final answer** is assembled and returned to the user.

---

## Extending & Customizing

- Add new agents by creating a file in `Agents/` and registering in `OrchestratorAgent`.
- Update ontology by uploading a new file via `/upload-ontology/`.
- Change chunk size, embedding model, or vector DB in `DataAgent`.
- Add new business rules or visualization types in respective agents.

---

## Notes

- All agents use LangGraph for workflow orchestration and LangChain for LLM/tool integration.
- DataAgent uses FAISS for local, fast vector search; no cloud vector DB required.
- OntologyAgent supports open-source embeddings for semantic mapping.
- VisualizationAgent supports both Plotly and Matplotlib for flexible charting.

---

## Contact & Support

For questions or issues, please refer to this README or contact the project maintainer.

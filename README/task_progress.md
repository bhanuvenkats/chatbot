# AI Chatbot Sales Analysis Implementation Progress

## Todo List

- [x] Analyze requirements and data sources
- [x] Design agentic architecture (agents, LLMs, memory, storage)
- [x] Plan data storage (Azure Blob Storage integration)
- [x] Define data ingestion and preprocessing (chunking, embeddings, ontologies, metadata)
- [x] Design RAG pipeline for data retrieval
- [x] Specify agent instructions, reasoning, and tool usage
- [ ] Implement chatbot interface (API/backend)
- [ ] Integrate visualization (tables/charts)
- [ ] Test with sample queries

---

## Step 1: Requirements & Data Sources

**Business Need:**  
Build an AI chatbot to answer complex sales and active stores queries for business users.

**Data Source:**  
Excel/CSV files, to be stored in Azure Blob Storage for production.

**Supported Queries:**  
- Sales by brand/month
- Year-over-year comparisons
- Summaries by region/category
- Active stores
- Advanced analytics (top-N, quarter comparisons)
- Tables/charts

**Agentic Architecture:**  
- Modular agents (Orchestrator, Query Understanding, Ontology, Data, Retrieval, Reasoning, Visualization)
- LLMs for NLU, reasoning, orchestration
- Memory (short-term, long-term)
- Storage (Azure Blob, vector DB)
- Ontologies, metadata, chunking, embeddings, RAG pipeline

---

## Step 2: Agentic Architecture Design

**Agents and Responsibilities:**
- **Orchestrator Agent:** Entry point, manages context, coordinates agents, routes queries.
- **Query Understanding Agent:** Uses LLM for NLU, parses queries, extracts intent/entities, generates instructions.
- **Ontology Agent:** Loads/manages business ontologies and metadata, maps columns/values to business concepts, enriches data.
- **Data Agent:** Connects to Azure Blob Storage, fetches/parses data, validates, preprocesses, chunks, generates embeddings, stores in vector DB.
- **Retrieval Agent (RAG):** Performs semantic search in vector DB, retrieves relevant data chunks, augments results with ontology/metadata.
- **Reasoning Agent:** Composes multi-step reasoning for complex queries, uses LLM for analytics/business logic.
- **Visualization Agent:** Generates tables/charts from results, formats output for chatbot/web UI.

**LLMs:**
- Main LLM (e.g., GPT-4, Azure OpenAI, Llama-3) for NLU, reasoning, orchestration.
- Specialized LLMs for extraction, semantic search, code generation.
- Optional fine-tuned LLMs for domain-specific queries.

**Memory & Storage:**
- Short-term: Session context, recent queries (in-memory, Redis).
- Long-term: Embeddings, ontologies, metadata, historical queries (vector DB, Azure SQL/PostgreSQL).
- Data Storage: Azure Blob Storage for raw Excel/CSV; optionally structured DB for normalized data.

**Agent Interactions:**
- Agents communicate via API calls, shared memory/context, or message passing.
- Modular design allows independent scaling and deployment.

---

## Step 3: Data Storage Planning (Azure Blob Storage Integration)

**Azure Blob Storage Integration Plan:**
- **Uploading Data:** Use Azure Portal, Azure CLI (`az storage blob upload`), or Python SDK (`azure-storage-blob`) to upload Excel/CSV files to a designated container (e.g., `sales-data`). Organize files by date, version, or business unit.
- **Accessing Data:** Data Agent uses Azure SDK for Python to authenticate and access blobs. Secure access via connection string or managed identity. Example code:
  ```python
  from azure.storage.blob import BlobServiceClient
  blob_service_client = BlobServiceClient.from_connection_string("<connection_string>")
  container_client = blob_service_client.get_container_client("sales-data")
  blob_client = container_client.get_blob_client("Bhanu_Venkat_Task1.csv")
  data = blob_client.download_blob().readall()
  ```
  Parse data using pandas (`pd.read_csv` or `pd.read_excel`).
- **Security & Scalability:** Use Azure IAM/RBAC for access control, enable encryption, set up lifecycle management for old data, automate uploads via CI/CD or data pipelines.
- **Automation:** Schedule regular uploads/updates (Azure Data Factory, Logic Apps, or custom scripts). Notify agents of new data via event triggers (Azure Event Grid).
- **Integration with Other Storage:** Optionally sync data to Azure SQL/PostgreSQL for structured queries. Store embeddings in a vector DB (Azure Cognitive Search, Pinecone, FAISS).

---

## Step 4: Data Ingestion & Preprocessing

**Pipeline Overview:**
- **Data Reading & Validation:** Data Agent reads Excel/CSV from Azure Blob Storage using pandas. Validates columns against expected schema, handles missing values, data types, and normalization.
- **Chunking:** Split data into logical units for semantic search and efficient retrieval. Strategies include chunking by month, brand, region, product category, or custom business logic (e.g., quarter, top-N products). Each chunk is a subset of the dataframe, stored with metadata.
- **Embeddings Generation:** For each chunk, generate a vector embedding using an embedding model (OpenAI, Azure, HuggingFace). Input includes chunk data plus metadata/ontology context. Store embeddings in a vector database (Azure Cognitive Search, Pinecone, FAISS) with references to chunk data.
- **Ontologies & Metadata Mapping:** Ontology Agent loads business ontologies and metadata (from files or DB), maps column names/values to business concepts, and enriches each chunk with ontology tags and metadata (region, product category, time period). Metadata is stored alongside chunk and embedding for semantic enrichment.
- **Storage & Indexing:** Store chunked data, embeddings, and metadata in vector DB. Index by business concepts, time, region, product, etc. Enable fast semantic search and retrieval for RAG pipeline.
- **Automation & Updates:** Automate ingestion pipeline to run on new data uploads.

---

## Step 5: RAG Pipeline Design (Retrieval-Augmented Generation)

**Pipeline Overview:**
- **Semantic Retrieval:** On user query, Orchestrator and Query Understanding Agents parse the query and generate an embedding representing intent/entities. Retrieval Agent uses this embedding to perform semantic search in the vector DB, retrieving the most relevant data chunks (e.g., sales for a brand in a month, active stores by region).
- **Augmentation with Ontologies & Metadata:** Retrieved chunks are enriched by the Ontology Agent, which adds business context (e.g., mapping product codes to names, regions to business units). Metadata (e.g., time period, category, brand) is attached to each chunk to support reasoning and visualization.
- **Generation with LLM:** Reasoning Agent, powered by an LLM, receives the retrieved and enriched data. The LLM composes a natural language answer, performs calculations (comparisons, aggregations), and generates business insights. For advanced queries (e.g., "Top 5 products by sales last quarter vs same quarter last year"), the Reasoning Agent orchestrates multi-step retrieval and analysis.
- **Visualization:** If the query requests a table or chart, the Visualization Agent formats the results using libraries like matplotlib or plotly. The final answer (text, table, chart) is returned to the user via the Orchestrator Agent.
- **Multi-Step Reasoning:** For complex queries, the pipeline supports iterative retrieval and reasoning (e.g., retrieve sales for two periods, compare, rank, and visualize). Orchestrator Agent manages context and coordinates multiple retrieval and reasoning steps.
- **Accuracy & Explainability:** Each answer includes supporting data and reasoning steps for transparency.

---

## Step 6: Agent Instructions, Reasoning, and Tool Usage

**Agent Instructions:**
- **Orchestrator Agent:** Receives user queries, maintains session context, routes requests to appropriate agents, assembles final responses. Uses FastAPI for API interface, session/context management (Redis or in-memory), orchestrates agent calls.
- **Query Understanding Agent:** Parses natural language queries, extracts entities (brand, product, time, region), determines intent, generates structured instructions for downstream agents. Uses LLM API (OpenAI GPT-4, Azure OpenAI, Llama-3), spaCy or NLTK for entity extraction, custom prompt templates.
- **Ontology Agent:** Loads business ontologies and metadata, maps column names and values to business concepts, enriches queries and data chunks with semantic context. Uses JSON/YAML ontology files, pandas for mapping, custom logic for enrichment.
- **Data Agent:** Connects to Azure Blob Storage, fetches and parses Excel/CSV data, validates schema, preprocesses, chunks data, and generates embeddings. Uses Azure SDK for Python (`azure-storage-blob`), pandas, numpy, openpyxl, embedding model API (OpenAI, HuggingFace).
- **Retrieval Agent (RAG):** Performs semantic search in vector DB using query embeddings, retrieves relevant data chunks, augments results with ontology/metadata. Uses Vector DB API (Azure Cognitive Search, Pinecone, FAISS), embedding similarity search, pandas for chunk handling.
- **Reasoning Agent:** Composes multi-step reasoning for complex queries, performs calculations (comparisons, aggregations, rankings), generates business insights using LLM. Uses LLM API (OpenAI GPT-4, Azure OpenAI, Llama-3), pandas/numpy for calculations, custom prompt engineering.
- **Visualization Agent:** Formats results as tables or charts for chatbot or web UI, using visualization libraries. Uses matplotlib, plotly, pandas (for tables), API response formatting (JSON, HTML).

**Reasoning & Collaboration:**
- Agents collaborate by passing structured data and instructions via API calls or shared context.
- Orchestrator manages multi-step workflows, ensuring agents work in sequence or parallel as needed.
- Reasoning Agent can request additional retrievals or clarifications from other agents for complex queries.
- Each agent logs its actions for traceability and debugging.

**Tool & Library Summary:**
- **API/Backend:** FastAPI
- **Data Access:** Azure SDK for Python, pandas, openpyxl
- **LLMs:** OpenAI GPT-4, Azure OpenAI, Llama-3
- **Embeddings & Vector DB:** OpenAI, HuggingFace, Azure Cognitive Search, Pinecone, FAISS
- **Ontology/Metadata:** JSON/YAML files, pandas
- **Visualization:** matplotlib, plotly
- **Session/Memory:** Redis, in-memory store

---

*Next step: Implement chatbot interface (API/backend).*

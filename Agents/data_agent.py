"""
🔥 DataAgent - Azure Blob Storage Loader with TOOLS
"""

import os
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import pandas as pd  # Mock for demo
from typing import Dict, Any
from dataclasses import dataclass
# from langchain_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
import logging
from utils import get_openai_api_key, get_azure_blob_config
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
logger = logging.getLogger(__name__)

@dataclass
class DataState:
    blob_name: str
    dataframe_info: Dict[str, Any] = None
    data_sample: Dict[str, Any] = None

class DataAgent:
    def __init__(self):
        connection_string, container_name = get_azure_blob_config()
        self.connection_string = connection_string
        self.container_name = container_name
        # Use OpenAI GPT-4o model
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=get_openai_api_key())
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.chunk_size = 100
        self.chunks = []
        self.chunk_texts = []
        self.embeddings = None
        self.faiss_index = None
        self.index_path = "chunks.index"
        self.metadata = []  # List of dicts: chunk info

        # Try to load FAISS index if exists
        try:
            self.faiss_index = faiss.read_index(self.index_path)
            logger.info("FAISS index loaded from disk.")
        except Exception:
            logger.info("No FAISS index found, will build on data load.")

        # 🔥 DATA LOADING TOOL
        self.tools = [self.load_blob_data]
        self.workflow = self._build_data_workflow()

    def load_and_chunk_data(self, file_path: str):
        """
        Load Excel/CSV, chunk DataFrame, create text for each chunk.
        """
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        elif file_path.endswith(".xlsx"):
            df = pd.read_excel(file_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or Excel.")
        self.chunks = [df.iloc[i:i+self.chunk_size] for i in range(0, len(df), self.chunk_size)]
        self.chunk_texts = [" ".join(chunk.astype(str).values.flatten()) for chunk in self.chunks]
        self.metadata = [{"start": i, "end": i+self.chunk_size, "shape": chunk.shape} for i, chunk in enumerate(self.chunks)]
        logger.info(f"Loaded {len(df)} rows, chunked into {len(self.chunks)} chunks.")

    def build_embeddings_and_index(self):
        """
        Generate embeddings for each chunk and build FAISS index.
        """
        self.embeddings = self.model.encode(self.chunk_texts)
        d = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatL2(d)
        self.faiss_index.add(np.array(self.embeddings))
        faiss.write_index(self.faiss_index, self.index_path)
        logger.info(f"Embeddings generated and FAISS index built/persisted.")

    def search_chunks(self, query: str, top_k: int = 5):
        """
        Embed query and search for most similar chunks.
        Returns: list of chunk DataFrames and metadata.
        """
        if self.faiss_index is None or self.embeddings is None:
            raise RuntimeError("FAISS index not built. Load data and build index first.")
        query_emb = self.model.encode([query])
        D, I = self.faiss_index.search(np.array(query_emb), top_k)
        results = [{"chunk": self.chunks[i], "metadata": self.metadata[i], "score": float(D[0][idx])} for idx, i in enumerate(I[0])]
        return results

    @tool
    def load_blob_data(self, blob_name: str) -> Dict[str, Any]:
        """Load CSV/Excel from Azure Blob Storage, chunk, embed, and index. Skip if index exists."""
        # Check if index already exists
        if os.path.exists(self.index_path):
            try:
                self.faiss_index = faiss.read_index(self.index_path)
                logger.info("FAISS index already exists, skipping data processing.")
                return {
                    "num_chunks": len(self.chunks),
                    "index_path": self.index_path,
                    "status": "already_indexed"
                }
            except Exception:
                logger.warning("Failed to load existing FAISS index, will rebuild.")

        # REAL AZURE-BLOB CODE (uncomment for production)
        """
        from azure.storage.blob import BlobServiceClient
        blob_service_client = BlobServiceClient.from_connection_string(self.connection_string)
        blob_client = blob_service_client.get_blob_client(container=self.container_name, blob=blob_name)
        with open("temp.xlsx", "wb") as f:
            f.write(blob_client.download_blob().readall())
        file_path = "temp.xlsx"
        """
        # For demo, use local file
        file_path = blob_name
        self.load_and_chunk_data(file_path)
        self.build_embeddings_and_index()
        return {
            "num_chunks": len(self.chunks),
            "index_path": self.index_path,
            "status": "loaded_and_indexed"
        }

    def _build_data_workflow(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", """DATA AGENT:
            Load data from Azure Blob using load_blob_data() tool
            Chunk, embed, and index data for similarity search.
            Say "DATA_LOADED" when complete."""),
            MessagesPlaceholder("messages"),
            MessagesPlaceholder("agent_scratchpad")
        ])
        
        data_agent = create_react_agent(self.llm, self.tools, prompt=prompt)
        
        workflow = StateGraph(DataState)
        def data_node(state):
            # Check if index exists before processing
            if os.path.exists(self.index_path):
                try:
                    self.faiss_index = faiss.read_index(self.index_path)
                    logger.info("FAISS index already exists, skipping data processing in workflow.")
                    return DataState(
                        blob_name=state.blob_name,
                        dataframe_info={
                            "num_chunks": len(self.chunks),
                            "index_path": self.index_path
                        },
                        data_sample={"rows": min(5, len(self.chunks))}
                    )
                except Exception:
                    logger.warning("Failed to load existing FAISS index, will rebuild.")

            result = data_agent.invoke({
                "messages": [HumanMessage(content=f"Load: {state.blob_name}")]
            })
            # Return chunk/index info
            return DataState(
                blob_name=state.blob_name,
                dataframe_info={
                    "num_chunks": len(self.chunks),
                    "index_path": self.index_path
                },
                data_sample={"rows": min(5, len(self.chunks))}
            )

        workflow.add_node("data_load", data_node)
        workflow.set_entry_point("data_load")
        workflow.add_edge("data_load", END)
        return workflow.compile()

    def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """🔥 MAIN ENTRYPOINT - Called by Orchestrator."""
        blob_name = None
        if context is not None:
            blob_name = context.get("blob_name")
        if not blob_name:
            logger.error("No blob_name provided to DataAgent.")
            return {
                "agent": "data",
                "status": "error",
                "error": "No blob_name provided"
            }
        # Check if index exists before processing
        if os.path.exists(self.index_path):
            try:
                self.faiss_index = faiss.read_index(self.index_path)
                logger.info("FAISS index already exists, skipping data processing in process().")
                return {
                    "agent": "data",
                    "blob_name": blob_name,
                    "dataframe_info": {
                        "num_chunks": len(self.chunks),
                        "index_path": self.index_path
                    },
                    "status": "already_indexed"
                }
            except Exception:
                logger.warning("Failed to load existing FAISS index, will rebuild.")

        # Otherwise, process data
        self.load_and_chunk_data(blob_name)
        self.build_embeddings_and_index()
        return {
            "agent": "data",
            "blob_name": blob_name,
            "dataframe_info": {
                "num_chunks": len(self.chunks),
                "index_path": self.index_path
            },
            "status": "loaded_and_indexed"
        }

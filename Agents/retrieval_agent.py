"""
🔥 RetrievalAgent - Vector Search RAG with TOOLS
"""

import os
import json
from typing import Dict, Any, List
from dataclasses import dataclass
# from langchain_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
import logging
from utils import get_openai_api_key
logger = logging.getLogger(__name__)
import numpy as np  # For mock similarity scores

@dataclass
class RetrievalState:
    query: str
    dataframe_info: Dict[str, Any] = None
    retrieved_chunks: List[Dict[str, Any]] = None
    relevance_scores: List[float] = None

class RetrievalAgent:
    def __init__(self):
        # Use OpenAI GPT-4o model
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=get_openai_api_key())
        
        # 🔥 VECTOR SEARCH TOOLS
        self.tools = [
            self.semantic_search,
            self.rerank_results,
            self.filter_by_relevance
        ]
        self.workflow = self._build_retrieval_workflow()
    
    @tool
    def semantic_search(self, query: str, dataframe_info: Dict, faiss_index=None, chunk_texts=None, metadata=None, model=None, top_k: int = 5) -> List[Dict]:
        """Perform semantic search on real DataFrame chunks using FAISS index and embeddings."""
        if faiss_index is None or chunk_texts is None or model is None:
            raise RuntimeError("Missing FAISS index, chunk_texts, or model for semantic search.")
        # Embed query
        query_emb = model.encode([query])
        D, I = faiss_index.search(np.array(query_emb), top_k)
        results = []
        for idx, i in enumerate(I[0]):
            chunk_info = {
                "chunk_id": int(i),
                "content": chunk_texts[i][:500],  # Truncate for display
                "metadata": metadata[i] if metadata and i < len(metadata) else {},
                "embedding_similarity": float(D[0][idx])
            }
            results.append(chunk_info)
        return results
    
    @tool
    def rerank_results(self, chunks: List[Dict], query: str) -> List[Dict]:
        """Re-rank chunks by query relevance."""
        prompt = f"""
        Query: "{query}"
        Re-rank these chunks by relevance (0-1 score):
        {json.dumps([c['content'][:100] for c in chunks], indent=2)}
        Return sorted list with updated scores.
        """
        result = self.llm.invoke(prompt)
        # Mock reranking
        for chunk in chunks:
            chunk["rerank_score"] = np.random.uniform(0.8, 0.99)
        return sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
    
    @tool
    def filter_by_relevance(self, chunks: List[Dict], threshold: float = 0.8) -> List[Dict]:
        """Filter chunks below relevance threshold."""
        filtered = [c for c in chunks if c.get("embedding_similarity", 0) >= threshold]
        return filtered
    
    def _build_retrieval_workflow(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", """RETRIEVAL AGENT - RAG Pipeline:
            1. semantic_search(query, dataframe_info) → Top 10 chunks
            2. rerank_results(chunks, query) → Re-score  
            3. filter_by_relevance(chunks, 0.8) → Final top 5
            Say "RETRIEVAL_COMPLETE" when done."""),
            MessagesPlaceholder("messages"),
            MessagesPlaceholder("agent_scratchpad")
        ])
        
        retrieval_agent = create_react_agent(self.llm, self.tools, prompt=prompt)
        
        workflow = StateGraph(RetrievalState)
        def retrieval_node(state):
            # Get real index, chunk_texts, and metadata from context/dataframe_info
            faiss_index = None
            chunk_texts = None
            metadata = None
            model = None
            if state.dataframe_info:
                faiss_index = state.dataframe_info.get("faiss_index")
                chunk_texts = state.dataframe_info.get("chunk_texts")
                metadata = state.dataframe_info.get("metadata")
                model = state.dataframe_info.get("model")
            if not (faiss_index and chunk_texts and model):
                logger.error("Missing FAISS index, chunk_texts, or model in dataframe_info for retrieval.")
                return RetrievalState(
                    query=state.query,
                    dataframe_info=state.dataframe_info,
                    retrieved_chunks=[],
                    relevance_scores=[]
                )
            # Use semantic_search tool
            retrieved_chunks = self.semantic_search(
                state.query,
                state.dataframe_info,
                faiss_index=faiss_index,
                chunk_texts=chunk_texts,
                metadata=metadata,
                model=model,
                top_k=5
            )
            # Optionally rerank and filter
            reranked = self.rerank_results(retrieved_chunks, state.query)
            filtered = self.filter_by_relevance(reranked, threshold=0.8)
            return RetrievalState(
                query=state.query,
                dataframe_info=state.dataframe_info,
                retrieved_chunks=filtered,
                relevance_scores=[c["embedding_similarity"] for c in filtered]
            )

        workflow.add_node("retrieve", retrieval_node)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", END)
        return workflow.compile()
    
    def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """🔥 MAIN ENTRYPOINT - Full RAG pipeline using real vector search."""
        dataframe_info = context.get("dataframe_info", {})
        # dataframe_info must include: faiss_index, chunk_texts, metadata, model
        state = RetrievalState(query=query, dataframe_info=dataframe_info)
        final_state = self.workflow.invoke(state)

        result = {
            "agent": "retrieval",
            "query": query,
            "retrieved_chunks": final_state.retrieved_chunks,
            "num_chunks": len(final_state.retrieved_chunks),
            "avg_relevance": np.mean(final_state.relevance_scores) if final_state.relevance_scores else 0,
            "top_chunk": final_state.retrieved_chunks[0] if final_state.retrieved_chunks else None,
            "status": "retrieval_complete"
        }

        logger.info(f"✅ Retrieval: {len(final_state.retrieved_chunks)} chunks, avg score: {result['avg_relevance']:.3f}")
        return result

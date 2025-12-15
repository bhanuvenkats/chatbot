"""
🔥 OntologyAgent - Technical → Business Term Mapping
"""
import json
import os
from typing import Dict, Any, List
from dataclasses import dataclass
# from langchain_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
import logging
from utils import get_openai_api_key
import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
logger = logging.getLogger(__name__)

@dataclass
class OntologyState:
    instructions: Dict[str, Any]
    technical_terms: List[str] = None
    business_mapping: Dict[str, str] = None
    resolved_instructions: Dict[str, Any] = None

class OntologyAgent:
    def __init__(self):
        # Use OpenAI GPT-4o model
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=get_openai_api_key())
        self.ontology_df = None
        self.ontology_embeddings = None
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")  # Open-source model

    def load_ontology_file(self, file_path: str):
        """
        Load ontology from CSV/Excel, table it, and create embeddings.
        """
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        elif file_path.endswith(".xlsx"):
            df = pd.read_excel(file_path)
        else:
            raise ValueError("Unsupported file format. Use CSV or Excel.")
        self.ontology_df = df
        # Create embeddings for each row (combine column name + description)
        texts = [f"{row['Channel']} {row['Sales channel type (Minimart, Grocery, Hypermarket).']}" if 'Channel' in row else " ".join(map(str, row)) for _, row in df.iterrows()]
        self.ontology_embeddings = self.embedding_model.encode(texts)
        logger.info(f"Ontology loaded: {len(df)} rows, embeddings shape: {np.array(self.ontology_embeddings).shape}")

    def semantic_map(self, query: str) -> Dict[str, str]:
        """
        Map query terms to ontology using embedding similarity.
        Returns best-matching ontology row for each term.
        """
        if self.ontology_df is None or self.ontology_embeddings is None:
            raise RuntimeError("Ontology not loaded. Upload ontology file first.")
        # Embed query terms
        query_emb = self.embedding_model.encode([query])
        # Compute cosine similarity
        sims = np.dot(self.ontology_embeddings, query_emb[0]) / (np.linalg.norm(self.ontology_embeddings, axis=1) * np.linalg.norm(query_emb[0]) + 1e-8)
        best_idx = int(np.argmax(sims))
        best_row = self.ontology_df.iloc[best_idx]
        return dict(best_row)

    @tool
    def map_technical_to_business(self, technical_terms: List[str]) -> Dict[str, str]:
        """
        Map technical terms to business terms using loaded ontology and embeddings.
        """
        if self.ontology_df is None or self.ontology_embeddings is None:
            raise RuntimeError("Ontology not loaded. Please upload ontology file first.")
        # Use semantic mapping
        mapping = {}
        for term in technical_terms:
            best_match = self.semantic_map(term)
            # Use the most relevant column as business term, fallback to term itself
            business_term = None
            for col in self.ontology_df.columns:
                if isinstance(best_match.get(col, None), str) and best_match.get(col):
                    business_term = best_match.get(col)
                    break
            mapping[term] = business_term if business_term else term
        return mapping

    def _build_ontology_workflow(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", """ONTOLOGY AGENT:
            Map technical database terms → business friendly terms
            Use map_technical_to_business() tool
            Update instructions with business terms
            Say "ONTOLOGY_COMPLETE" when done."""),
            MessagesPlaceholder("messages"),
            MessagesPlaceholder("agent_scratchpad")
        ])
        
        ontology_agent = create_react_agent(self.llm, self.tools, prompt=prompt)
        
        workflow = StateGraph(OntologyState)
        def ontology_node(state):
            # Extract technical terms from instructions if present, else empty list
            technical_terms = state.instructions.get("technical_terms", [])
            if not technical_terms:
                # Try to infer from instructions keys
                technical_terms = [k for k in state.instructions.keys() if isinstance(k, str)]
            # Use the tool to map technical to business terms
            business_mapping = self.map_technical_to_business(technical_terms)
            # Optionally, update instructions with business terms
            resolved_instructions = dict(state.instructions)
            resolved_instructions["business_metrics"] = list(business_mapping.values())
            return OntologyState(
                instructions=state.instructions,
                technical_terms=technical_terms,
                business_mapping=business_mapping,
                resolved_instructions=resolved_instructions
            )

        workflow.add_node("ontology", ontology_node)
        workflow.set_entry_point("ontology")
        workflow.add_edge("ontology", END)
        return workflow.compile()
    
    def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """🔥 MAIN ENTRYPOINT - Called by Orchestrator."""
        instructions = context.get("instructions", {})
        state = OntologyState(instructions=instructions)
        final_state = self.workflow.invoke(state)
        
        result = {
            "agent": "ontology",
            "input_instructions": instructions,
            "technical_to_business": final_state.business_mapping,
            "resolved_instructions": final_state.resolved_instructions,
            "status": "ontology_mapped",
            "confidence": 0.98
        }
        
        logger.info(f"✅ Ontology: Mapped {len(final_state.business_mapping)} terms")
        return result

    def upload_and_table_ontology(self, file_path: str):
        """
        Public method to be called from main.py endpoint.
        Loads ontology and creates embeddings.
        """
        self.load_ontology_file(file_path)
        logger.info("Ontology file uploaded and embeddings created.")

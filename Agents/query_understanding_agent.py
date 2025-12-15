"""
🔥 QueryUnderstandingAgent - NLU + Intent Extraction with TOOLS
"""

import os
from typing import Dict, Any, List
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
import logging
from utils import get_openai_api_key
logger = logging.getLogger(__name__)

from typing import Optional

@dataclass
class QueryState:
    query: str = ""
    entities: Optional[List[str]] = None
    intent: Optional[str] = None
    instructions: Optional[Dict[str, Any]] = None

class QueryUnderstandingAgent:
    def __init__(self):
        # Use OpenAI GPT-4o model
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=get_openai_api_key())
        
        # 🔥 3 BUILT-IN TOOLS
        self.tools = [self.extract_entities, self.classify_intent, self.generate_instructions]
        self.workflow = self._build_nlu_workflow()
    
    @tool
    def extract_entities(self, query: str, ontology_mapping: Dict[str, str] = None) -> List[str]:
        """Extract key entities using ontology mapping for better accuracy."""
        import json as _json
        ontology_str = f"\nOntology Mapping: {ontology_mapping}" if ontology_mapping else ""
        prompt = f'''
        Query: "{query}"
        {ontology_str}
        Extract entities (nouns, dates, metrics) as a JSON list, using the ontology mapping to resolve business/technical terms.
        Only output the JSON list, nothing else.
        Examples: ["sales", "Q4", "stores", "California"]
        '''
        result = self.llm.invoke(prompt)
        try:
            entities = _json.loads(result.content.strip())
            if isinstance(entities, list):
                return entities
            else:
                logger.warning(f"extract_entities: LLM output not a list: {entities}")
                return []
        except Exception as e:
            logger.error(f"extract_entities: Failed to parse LLM output: {result.content} | Error: {e}")
            return []

    @tool
    def classify_intent(self, query: str, entities: List[str], ontology_mapping: Dict[str, str] = None) -> str:
        """Classify intent using ontology mapping for context."""
        ontology_str = f"\nOntology Mapping: {ontology_mapping}" if ontology_mapping else ""
        prompt = f'''
        Query: "{query}"
        Entities: {entities}
        {ontology_str}
        Classify the user's intent as a single word from: trend_analysis, comparison, retrieval, visualization, data_lookup.
        Only output the intent word, nothing else.
        '''
        result = self.llm.invoke(prompt)
        intent = result.content.strip().lower()
        allowed_intents = {"trend_analysis", "comparison", "retrieval", "visualization", "data_lookup"}
        if intent in allowed_intents:
            return intent
        else:
            logger.warning(f"classify_intent: LLM output not a valid intent: {intent}")
            return ""

    @tool
    def generate_instructions(self, intent: str, entities: List[str], ontology_mapping: Dict[str, str] = None) -> Dict[str, Any]:
        """Generate execution instructions for downstream agents using ontology mapping."""
        import json as _json
        ontology_str = f"\nOntology Mapping: {ontology_mapping}" if ontology_mapping else ""
        prompt = f'''
        Entities: {entities}
        Intent: {intent}
        {ontology_str}
        Generate a JSON object with execution instructions for downstream agents, using the ontology mapping to resolve business/technical terms.
        The object should include keys like "intent", "blob_name", "metrics", "filters", etc.
        Only output the JSON object, nothing else.
        '''
        result = self.llm.invoke(prompt)
        try:
            instructions = _json.loads(result.content.strip())
            if isinstance(instructions, dict):
                return instructions
            else:
                logger.warning(f"generate_instructions: LLM output not a dict: {instructions}")
                return {}
        except Exception as e:
            logger.error(f"generate_instructions: Failed to parse LLM output: {result.content} | Error: {e}")
            return {}
    
    def _build_nlu_workflow(self):
        """Full ReAct agent workflow."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """NLU AGENT - 3 Step Process:
            1. extract_entities(query)
            2. classify_intent(query, entities)  
            3. generate_instructions(intent, entities)
            Say "NLU_COMPLETE" when finished."""),
            MessagesPlaceholder("messages"),
            MessagesPlaceholder("agent_scratchpad")
        ])
        
        nlu_agent = create_react_agent(self.llm, self.tools, prompt=prompt)
        
        workflow = StateGraph(QueryState)
        def nlu_node(state):
            # Accept ontology_mapping from state if present
            ontology_mapping = getattr(state, "ontology_mapping", None)
            # Use the ReAct agent to orchestrate tool calls and extract state
            result = nlu_agent.invoke({
                "messages": [HumanMessage(content=state.query)]
            })
            # Try to extract entities, intent, and instructions from the tool outputs
            entities = None
            intent = None
            instructions = None
            # If the agent used tool calls, parse their outputs
            if hasattr(result, "tool_calls") and result.tool_calls:
                for call in result.tool_calls:
                    if call.get("name") == "extract_entities":
                        entities = call.get("output")
                    elif call.get("name") == "classify_intent":
                        intent = call.get("output")
                    elif call.get("name") == "generate_instructions":
                        instructions = call.get("output")
            # Fallback: if not found, call tools directly
            if entities is None:
                entities = self.extract_entities(state.query, ontology_mapping)
            if intent is None:
                intent = self.classify_intent(state.query, entities, ontology_mapping)
            if instructions is None:
                instructions = self.generate_instructions(intent, entities, ontology_mapping)
            return QueryState(
                query=state.query,
                entities=entities,
                intent=intent,
                instructions=instructions
            )

        workflow.add_node("nlu", nlu_node)
        workflow.set_entry_point("nlu")
        workflow.add_edge("nlu", END)
        return workflow.compile()
    
    def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """🔥 MAIN ENTRYPOINT - Called by Orchestrator."""
        ontology_mapping = None
        if context is not None:
            ontology_mapping = context.get("ontology_mapping")
        state = QueryState(query=query)
        # Attach ontology_mapping to state for use in nlu_node
        setattr(state, "ontology_mapping", ontology_mapping)
        final_state = self.workflow.invoke(state)
        
        result = {
            "agent": "query_understanding",
            "input_query": query,
            "entities": final_state.entities,
            "intent": final_state.intent,
            "instructions": final_state.instructions,
            "status": "nlu_complete",
            "confidence": 0.95
        }
        
        logger.info(f"✅ NLU: {final_state.intent} → {final_state.instructions}")
        return result

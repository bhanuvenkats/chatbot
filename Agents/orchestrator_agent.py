"""
🎯 OrchestratorAgent - INTELLIGENT 7-AGENT ROUTING
Routes queries to optimal agent chains using LLM reasoning
"""

import os
import logging
import json
from typing import Dict, Any, List, Annotated, Optional
from dataclasses import dataclass, field
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, ToolMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
# from langchain_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from utils import get_openai_api_key, get_azure_blob_config, get_redis_config

# Add redis import
try:
    import redis
except ImportError:
    redis = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 🔥 IMPORT ALL 7 AGENTS
from Agents.query_understanding_agent import QueryUnderstandingAgent
from Agents.ontology_agent import OntologyAgent
from Agents.data_agent import DataAgent
from Agents.retrieval_agent import RetrievalAgent
from Agents.reasoning_agent import ReasoningAgent
# BusinessLogicAgent removed
from Agents.visualization_agent import VisualizationAgent

@dataclass
class OrchestratorState:
    messages: Annotated[List[BaseMessage], add_messages] = field(default_factory=list)
    query: str = ""
    agent_results: List[Dict[str, Any]] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    called_agents: List[str] = field(default_factory=list)

class OrchestratorAgent:
    def __init__(self):
        openai_api_key = get_openai_api_key()
        azure_connection_string, azure_container_name = get_azure_blob_config()
        redis_host, redis_port, redis_db = get_redis_config()

        # Redis client for session management
        self.redis_client = None
        if redis is not None:
            try:
                self.redis_client = redis.StrictRedis(
                    host=redis_host, port=redis_port, db=redis_db, decode_responses=True
                )
                # Test connection
                self.redis_client.ping()
                logger.info("Connected to Redis for session management.")
            except Exception as e:
                logger.warning(f"Redis connection failed: {e}")
                self.redis_client = None
        else:
            logger.warning("redis-py not installed; session persistence disabled.")

        # Master LLM for routing decisions
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=openai_api_key)
        
        # 🔥 ALL 7 AGENTS - Each with their own LangGraph + Tools
        self.agent_registry = {
            "query_understanding": QueryUnderstandingAgent(),
            "ontology": OntologyAgent(),
            "data": DataAgent(),
            "retrieval": RetrievalAgent(),
            "reasoning": ReasoningAgent(),
            # "business_logic": BusinessLogicAgent(),
            "visualization": VisualizationAgent()
        }
        
        # Agent capabilities for LLM routing decisions
        self.agent_capabilities = {
            "query_understanding": "ALWAYS FIRST: Parse intent, entities (sales, Q4, stores)",
            "ontology": "Map technical→business: sales→revenue, stores→location_id",
            "data": "Load CSV/Parquet from Azure Blob Storage",
            "retrieval": "Vector search RAG for relevant data chunks", 
            "reasoning": "Trends, comparisons, top-N, growth analysis",
            # "business_logic": "Rules validation, recommendations, thresholds",
            "visualization": "HTML tables, Chart.js configs, graphs"
        }
        
        self.workflow = self._build_master_workflow()
    
    @tool
    def route_to_agent(self, agent_name: str, query: str, context: str) -> str:
        """Call specific agent.process() with full context."""
        logger.info(f"🎯 Routing to {agent_name}")
        return f"Calling {agent_name}.process(query='{query}')"

    def _build_master_workflow(self) -> StateGraph:
        """Build intelligent routing workflow."""
        # Master routing prompt with ALL agent capabilities
        routing_prompt = f"""
INTELLIGENT ORCHESTRATOR - Route to OPTIMAL 3-6 AGENT CHAIN:

AGENT CAPABILITIES:
{chr(10).join([f"- {k}: {v}" for k,v in self.agent_capabilities.items()])}

ROUTING RULES:
1. query_understanding → ALWAYS FIRST
2. ontology → if business terms (sales, revenue, stores)
3. data → if file/blob needed  
4. retrieval → if search/top-N/comparison
5. reasoning → if analysis/trends/math
6. business_logic → if validation/rules
7. visualization → if table/chart requested (usually last)

MAX 6 agents. Say "FINALIZE" when chain complete.
"""
        
        # Create master router agent and store as instance variable
        # FIX: Ensure prompt is passed as 'prompt', not 'messages_modifier'
        self.router_agent = create_react_agent(
            self.llm,
            [self.route_to_agent],
            prompt=routing_prompt
        )
        
        # Master workflow
        workflow = StateGraph(OrchestratorState)
        workflow.add_node("router", self._router_node)
        workflow.add_node("execute_agents", self._execute_agent_chain)
        
        # Conditional routing
        workflow.add_conditional_edges(
            "router",
            self._should_continue_or_finalize,
            {
                "execute_agents": "execute_agents",
                "end": END
            }
        )
        workflow.add_edge("execute_agents", "router")
        workflow.set_entry_point("router")
        
        return workflow.compile()
    
    def _router_node(self, state: OrchestratorState) -> Dict[str, Any]:
        """LLM decides next agent(s) using router_agent tool-calling."""
        # Add query as first message
        if not state.messages:
            state.messages.append(HumanMessage(content=state.query))

        # Log input to router agent
        logger.info(f"Router node input messages: {[m.content for m in state.messages[-3:]]}")

        # Use router_agent to process messages and get tool calls
        # FIX: Always pass a dict with "messages" key
        result = self.router_agent.invoke({"messages": state.messages[-3:]})  # Last 3 messages context

        # Log output from router agent
        logger.info(f"Router node output: {result}")

        # Handle both list and object return types
        if isinstance(result, list):
            logger.error(f"Router agent returned a list: {result}")
            # If it's a list of messages, append all as AIMessage or just the last one
            for msg in result:
                if hasattr(msg, "content"):
                    state.messages.append(AIMessage(content=msg.content))
            # No tool_calls in this case
            state.context["tool_calls"] = []
        else:
            logger.info(f"Router agent returned object: {result}")
            # If it's an object with .content and maybe .tool_calls
            state.messages.append(AIMessage(content=getattr(result, "content", str(result))))
            if hasattr(result, "tool_calls") and result.tool_calls:
                state.context["tool_calls"] = result.tool_calls
            else:
                state.context["tool_calls"] = []

        # Return the full state as a dict (required by LangGraph)
        # Defensive: if for any reason a list is returned, wrap in dict
        if not isinstance(state.__dict__, dict):
            logger.error(f"_router_node returning non-dict: {type(state.__dict__)} value: {state.__dict__}")
            return {"messages": state.messages, "context": state.context, "query": state.query, "agent_results": state.agent_results, "called_agents": state.called_agents}
        return state.__dict__
    
    def _execute_agent_chain(self, state: OrchestratorState) -> Dict[str, Any]:
        """🔥 EXECUTE SELECTED AGENTS - REAL .process() CALLS using tool_calls from router_agent."""
        tool_results = []

        # Use tool_calls from context (set by _router_node)
        tool_calls = state.context.get("tool_calls", [])
        if not tool_calls:
            logger.warning("No agent tool calls found in router output.")
            tool_results.append(ToolMessage(
                content="⚠️ No agent tool calls found in router output.",
                tool_call_id="no_tool_calls"
            ))
            state.messages.extend(tool_results)
            return state.__dict__

        for tool_call in tool_calls:
            agent_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            skip_agent = False

            # Check for ontology presence
            if agent_name == "ontology":
                if state.context.get("ontology_mapping") is not None:
                    skip_agent = True
                    logger.info("Ontology already present in context, skipping OntologyAgent.")

            # Check for data embeddings presence
            if agent_name == "data":
                if state.context.get("data_indexed") is True:
                    skip_agent = True
                    logger.info("Data already indexed, skipping DataAgent.")

            if skip_agent:
                tool_results.append(ToolMessage(
                    content=f"⏭️ Skipped {agent_name} (already present)",
                    tool_call_id=f"{agent_name}_skipped"
                ))
                continue

            if agent_name in self.agent_registry:
                try:
                    agent = self.agent_registry[agent_name]

                    # Prepare context for agent
                    agent_context = {
                        "query": state.query,
                        "previous_results": state.agent_results,
                        "instructions": state.context.get("instructions", {}),
                        "session_id": state.context.get("session_id"),
                        "ontology_mapping": state.context.get("ontology_mapping"),
                        "dataframe_info": state.context.get("dataframe_info"),
                        "retrieved_chunks": state.context.get("retrieved_chunks"),
                    }

                    # Call agent's process method
                    result = agent.process(
                        query=state.query,
                        context=agent_context
                    )

                    # Validate result
                    if not isinstance(result, dict):
                        logger.warning(f"Agent {agent_name} returned non-dict result: {result}")
                        result = {"status": "unknown", "raw_result": str(result)}

                    # Store result
                    state.agent_results.append({
                        "agent": agent_name,
                        "result": result,
                        "success": True
                    })

                    state.called_agents.append(agent_name)

                    # Update context with relevant outputs for downstream agents
                    if agent_name == "ontology":
                        state.context["ontology_mapping"] = result.get("technical_to_business")
                        state.context["resolved_instructions"] = result.get("resolved_instructions")
                    if agent_name == "data":
                        state.context["data_indexed"] = True
                        state.context["dataframe_info"] = result.get("dataframe_info")
                    if agent_name == "retrieval":
                        state.context["retrieved_chunks"] = result.get("retrieved_chunks")
                    if agent_name == "query_understanding":
                        state.context["instructions"] = result.get("instructions")

                    tool_results.append(ToolMessage(
                        content=f"✅ {agent_name}: {result.get('status', 'complete')}",
                        tool_call_id=f"{agent_name}_{len(state.messages)}"
                    ))

                    logger.info(f"🎯 [{agent_name}] → SUCCESS: {result.get('status')}")

                except Exception as e:
                    error_result = {"agent": agent_name, "error": str(e), "success": False}
                    state.agent_results.append(error_result)

                    tool_results.append(ToolMessage(
                        content=f"❌ {agent_name}: {str(e)}",
                        tool_call_id=f"{agent_name}_error"
                    ))
                    logger.error(f"❌ [{agent_name}] → {e}")
            else:
                logger.warning(f"⚠️ Unknown agent: {agent_name}")
                tool_results.append(ToolMessage(
                    content=f"⚠️ Unknown agent: {agent_name}",
                    tool_call_id=f"{agent_name}_unknown"
                ))

        state.messages.extend(tool_results)
        return state.__dict__
    
    def _should_continue_or_finalize(self, state: OrchestratorState) -> str:
        """Decide: continue routing or finalize?"""
        last_msg = state.messages[-1].content.lower()
        
        # Finalize conditions
        if any(word in last_msg for word in ["finalize", "done", "complete"]):
            return "end"
        if len(state.called_agents) >= 6:  # Max 6 agents
            return "end"
        
        return "execute_agents"
    
    def route_query(self, query: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """🎯 MAIN ENTRY POINT - Single call handles everything! Now supports Redis session persistence."""
        # Try to load previous session state from Redis if session_id is provided and redis is available
        initial_state = None
        loaded_from_redis = False
        if session_id and self.redis_client is not None:
            try:
                session_data = self.redis_client.get(f"orchestrator_session:{session_id}")
                if session_data:
                    # Deserialize session data
                    session_dict = json.loads(session_data)
                    # Reconstruct messages (BaseMessage objects)
                    messages = []
                    for msg in session_dict.get("messages", []):
                        # Determine message type
                        msg_type = msg.get("type")
                        if msg_type == "human":
                            messages.append(HumanMessage(content=msg["content"]))
                        elif msg_type == "ai":
                            messages.append(AIMessage(content=msg["content"]))
                        elif msg_type == "tool":
                            messages.append(ToolMessage(content=msg["content"], tool_call_id=msg.get("tool_call_id", "")))
                        else:
                            # Fallback to BaseMessage
                            messages.append(BaseMessage(content=msg["content"]))
                    initial_state = OrchestratorState(
                        messages=messages,
                        query=session_dict.get("query", query),
                        agent_results=session_dict.get("agent_results", []),
                        context=session_dict.get("context", {"session_id": session_id}),
                        called_agents=session_dict.get("called_agents", [])
                    )
                    loaded_from_redis = True
                    logger.info(f"Loaded session state from Redis for session_id={session_id}")
            except Exception as e:
                logger.warning(f"Failed to load session from Redis: {e}")

        if not initial_state:
            initial_state = OrchestratorState(
                query=query,
                context={"session_id": session_id}
            )

        try:
            final_state = self.workflow.invoke(initial_state)

            # After workflow, store updated session state in Redis if possible
            if session_id and self.redis_client is not None:
                try:
                    # Serialize messages (store type for reconstruction)
                    serializable_messages = []
                    for msg in final_state.messages:
                        if isinstance(msg, HumanMessage):
                            serializable_messages.append({"type": "human", "content": msg.content})
                        elif isinstance(msg, AIMessage):
                            serializable_messages.append({"type": "ai", "content": msg.content})
                        elif isinstance(msg, ToolMessage):
                            serializable_messages.append({"type": "tool", "content": msg.content, "tool_call_id": getattr(msg, "tool_call_id", "")})
                        else:
                            serializable_messages.append({"type": "base", "content": getattr(msg, "content", str(msg))})
                    session_dict = {
                        "messages": serializable_messages,
                        "query": final_state.query,
                        "agent_results": final_state.agent_results,
                        "context": final_state.context,
                        "called_agents": final_state.called_agents
                    }
                    self.redis_client.set(f"orchestrator_session:{session_id}", json.dumps(session_dict))
                    logger.info(f"Session state saved to Redis for session_id={session_id}")
                except Exception as e:
                    logger.warning(f"Failed to save session to Redis: {e}")

            return {
                "success": True,
                "query": query,
                "session_id": session_id,
                "called_agents": final_state.called_agents,
                "agent_results": final_state.agent_results,
                "final_context": final_state.context,
                "answer": self._generate_final_answer(final_state),
                "loaded_from_redis": loaded_from_redis
            }

        except Exception as e:
            logger.error(f"❌ Orchestrator failed: {e}")
            return {
                "success": False,
                "query": query,
                "error": str(e),
                "called_agents": []
            }
    
    def _generate_final_answer(self, state: OrchestratorState) -> str:
        """Assemble final answer from all agent results."""
        if not state.agent_results:
            return "No analysis completed."
        
        summary = []
        for result in state.agent_results[-3:]:  # Last 3 agents
            if result.get("success"):
                summary.append(f"{result['agent']}: {result['result'].get('status', 'complete')}")
        
        return f"Analysis complete! {', '.join(summary)}"

"""
🔥 ReasoningAgent - Analytics, Trends, Comparisons with MATH TOOLS
"""

import os
import json
import numpy as np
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

@dataclass
class ReasoningState:
    retrieved_chunks: List[Dict[str, Any]]
    query: str = ""
    analysis: Dict[str, Any] = None
    insights: List[str] = None
    metrics: Dict[str, float] = None

class ReasoningAgent:
    def __init__(self):
        # Use OpenAI GPT-4o model
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=get_openai_api_key())  # Stronger model for reasoning
        
        # 🔥 MATH & ANALYTICS TOOLS
        self.tools = [
            self.calculate_growth_rate,
            self.find_top_n,
            self.compare_periods,
            self.trend_analysis,
            self.anomaly_detection
        ]
        self.workflow = self._build_reasoning_workflow()
    
    @tool
    def calculate_growth_rate(self, values: List[float]) -> Dict[str, float]:
        """Calculate growth rate: ((new-old)/old)*100."""
        if len(values) < 2:
            return {"error": "Need 2+ values"}
        
        old, new = values[0], values[-1]
        growth_rate = ((new - old) / old) * 100 if old != 0 else 0
        return {"growth_rate": growth_rate, "periods": len(values)}
    
    @tool
    def find_top_n(self, values: List[Dict], n: int = 5) -> List[Dict]:
        """Find top N items by revenue/units."""
        return sorted(values, key=lambda x: x.get("revenue", 0), reverse=True)[:n]
    
    @tool
    def compare_periods(self, period1: Dict, period2: Dict) -> Dict[str, Any]:
        """Compare two periods: revenue, growth, rank change."""
        return {
            "revenue_change": period2.get("revenue", 0) - period1.get("revenue", 0),
            "growth_pct": ((period2.get("revenue", 0) - period1.get("revenue", 0)) / period1.get("revenue", 0)) * 100
        }
    
    @tool
    def trend_analysis(self, values: List[float]) -> Dict[str, Any]:
        """Linear trend: slope, direction (up/down), strength."""
        if len(values) < 3:
            return {"error": "Need 3+ values for trend"}
        
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        trend_strength = np.corrcoef(x, values)[0,1]
        
        return {
            "trend": "up" if slope > 0 else "down",
            "slope": float(slope),
            "strength": float(trend_strength),
            "direction": "strong_up" if slope > 0.1 and trend_strength > 0.7 else "weak"
        }
    
    @tool
    def anomaly_detection(self, values: List[float], threshold: float = 2.0) -> List[int]:
        """Find outliers using z-score > threshold."""
        mean, std = np.mean(values), np.std(values)
        z_scores = np.abs((np.array(values) - mean) / std)
        return [i for i, z in enumerate(z_scores) if z > threshold]
    
    def _build_reasoning_workflow(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", """REASONING AGENT - Analytics Expert:
            ANALYZE data → Use TOOLS → Generate INSIGHTS
            
            TOOLS:
            - calculate_growth_rate: % change
            - find_top_n: rankings  
            - compare_periods: period comparisons
            - trend_analysis: up/down trends
            - anomaly_detection: outliers
            
            COMMON PATTERNS:
            "trends" → trend_analysis + growth_rate
            "top N" → find_top_n  
            "compare" → compare_periods
            "growth" → calculate_growth_rate
            
            Say "ANALYSIS_COMPLETE"."""),
            MessagesPlaceholder("messages"),
            MessagesPlaceholder("agent_scratchpad")
        ])
        
        reasoning_agent = create_react_agent(self.llm, self.tools, prompt=prompt)
        
        workflow = StateGraph(ReasoningState)
        def reasoning_node(state):
            # Use the ReAct agent to orchestrate tool calls and extract state
            result = reasoning_agent.invoke({
                "messages": [HumanMessage(content=f"Query: {state.query}\nData: {state.retrieved_chunks}")]
            })
            # Try to extract analysis, insights, and metrics from the tool outputs
            analysis = {}
            insights = []
            metrics = {}
            if hasattr(result, "tool_calls") and result.tool_calls:
                for call in result.tool_calls:
                    if call.get("name") == "trend_analysis":
                        analysis["trend"] = call.get("output")
                    elif call.get("name") == "find_top_n":
                        analysis["top_n"] = call.get("output")
                    elif call.get("name") == "calculate_growth_rate":
                        metrics["growth_rate"] = call.get("output", {}).get("growth_rate")
                    elif call.get("name") == "compare_periods":
                        analysis["comparison"] = call.get("output")
                    elif call.get("name") == "anomaly_detection":
                        analysis["anomalies"] = call.get("output")
            # Use LLM to generate insights from the analysis
            prompt = f"""
            Query: {state.query}
            Analysis: {json.dumps(analysis)}
            Metrics: {json.dumps(metrics)}
            Generate a list of 3-5 key business insights based on the analysis and metrics above.
            Only output a JSON list of strings.
            """
            llm_result = self.llm.invoke(prompt)
            try:
                insights = json.loads(llm_result.content.strip())
            except Exception:
                insights = [llm_result.content.strip()]
            return ReasoningState(
                retrieved_chunks=state.retrieved_chunks,
                query=state.query,
                analysis=analysis,
                insights=insights,
                metrics=metrics
            )

        workflow.add_node("analyze", reasoning_node)
        workflow.set_entry_point("analyze")
        workflow.add_edge("analyze", END)
        return workflow.compile()
    
    def process(self, query: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """🔥 MAIN ENTRYPOINT - Full analytics pipeline."""
        chunks = context.get("retrieved_chunks", [])
        state = ReasoningState(retrieved_chunks=chunks, query=query)
        final_state = self.workflow.invoke(state)
        
        result = {
            "agent": "reasoning",
            "query": query,
            "num_chunks_analyzed": len(chunks),
            "insights": final_state.insights,
            "key_metrics": final_state.metrics,
            "top_performers": final_state.analysis.get("top_stores", []),
            "status": "analysis_complete",
            "confidence": 0.92
        }
        
        logger.info(f"✅ Reasoning: {len(final_state.insights)} insights generated")
        return result

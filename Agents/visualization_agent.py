"""
🔥 VisualizationAgent - Tables & Charts Generator with TOOLS
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import io
import base64
from typing import Dict, Any, Optional
from dataclasses import dataclass
# from langchain_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, END
from utils import get_openai_api_key

@dataclass
class VisualizationState:
    data: Optional[pd.DataFrame] = None
    table_html: Optional[str] = None
    chart_json: Optional[str] = None
    chart_png: Optional[str] = None
    chart_type: Optional[str] = "bar"
    status: Optional[str] = None

class VisualizationAgent:
    def __init__(self):
        # Use OpenAI GPT-4o model
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=get_openai_api_key())
        
        # No LLM-exposed tools (all methods require DataFrame, not JSON-serializable)
        self.tools = []
        self.workflow = self._build_visualization_workflow()
    
    def generate_table_html(self, data: pd.DataFrame) -> str:
        """Generate HTML table from DataFrame."""
        return data.to_html()
    
    def generate_chart_plotly(self, data: pd.DataFrame, chart_type: str = "bar") -> str:
        """Generate chart (bar, line, pie) using Plotly, return JSON."""
        if chart_type == "bar":
            fig = px.bar(data)
        elif chart_type == "line":
            fig = px.line(data)
        elif chart_type == "pie":
            fig = px.pie(data, names=data.columns[0], values=data.columns[1])
        else:
            fig = px.bar(data)
        return fig.to_json()
    
    def generate_chart_matplotlib(self, data: pd.DataFrame, chart_type: str = "bar") -> str:
        """Generate chart (bar, line, pie) using Matplotlib, return base64 PNG."""
        fig, ax = plt.subplots()
        if chart_type == "bar":
            data.plot(kind="bar", ax=ax)
        elif chart_type == "line":
            data.plot(kind="line", ax=ax)
        elif chart_type == "pie":
            data.plot(kind="pie", ax=ax, y=data.columns[1])
        else:
            data.plot(kind="bar", ax=ax)
        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        return f"data:image/png;base64,{img_base64}"
    
    def _build_visualization_workflow(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", """VISUALIZATION AGENT:
            1. generate_table_html(data) → HTML table
            2. generate_chart_plotly(data, chart_type) → Chart JSON
            3. generate_chart_matplotlib(data, chart_type) → Chart PNG
            Say "VISUALIZATION_COMPLETE" when done.
            """),
            MessagesPlaceholder("messages"),
            MessagesPlaceholder("agent_scratchpad")
        ])
        
        visualization_agent = create_react_agent(self.llm, self.tools, prompt=prompt)
        
        workflow = StateGraph(VisualizationState)
        def visualization_node(state):
            # Use tools to generate outputs
            table_html = self.generate_table_html(state.data) if state.data is not None else None
            chart_json = self.generate_chart_plotly(state.data, state.chart_type) if state.data is not None else None
            chart_png = self.generate_chart_matplotlib(state.data, state.chart_type) if state.data is not None else None
            return VisualizationState(
                data=state.data,
                table_html=table_html,
                chart_json=chart_json,
                chart_png=chart_png,
                chart_type=state.chart_type,
                status="visualization_complete"
            )
        
        workflow.add_node("visualize", visualization_node)
        workflow.set_entry_point("visualize")
        workflow.add_edge("visualize", END)
        return workflow.compile()
    
    def process(self, data: pd.DataFrame, chart_type: str = "bar") -> Dict[str, Any]:
        """🔥 MAIN ENTRYPOINT - Full visualization pipeline."""
        state = VisualizationState(data=data, chart_type=chart_type)
        final_state = self.workflow.invoke(state)
        
        result = {
            "agent": "visualization",
            "table_html": final_state.table_html,
            "chart_json": final_state.chart_json,
            "chart_png": final_state.chart_png,
            "chart_type": chart_type,
            "status": final_state.status
        }
        
        return result

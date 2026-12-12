"""LangGraph 单 Agent 循环工作流构建。"""

import logging

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from knowledge_base_agent.agent.nodes import AgentNodes
from knowledge_base_agent.agent.routing import route_after_agent
from knowledge_base_agent.agent.state import AgentState
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor

logger = logging.getLogger(__name__)


def build_agent_graph(
    client: LLMClient,
    executor: ToolExecutor,
) -> CompiledStateGraph[
    AgentState,
    None,
    AgentState,
    AgentState,
]:
    """构建并编译不带 Checkpointer 的单 Agent 循环工作流。"""

    logger.debug("Agent graph construction started")

    nodes = AgentNodes(client, executor)

    builder = StateGraph(AgentState)

    builder.add_node("agent", nodes.agent)
    builder.add_node("tools", nodes.tools)

    builder.add_edge(START, "agent")
    builder.add_edge("tools", "agent")

    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "end": END,
        },
    )

    compiled = builder.compile()

    logger.debug("Agent graph compiled: nodes=2, fixed_edges=2, conditional_routes=2")

    return compiled

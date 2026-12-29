"""LangGraph 单 Agent 循环工作流构建。"""

import logging

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from knowledge_base_agent.agent.nodes import AgentNodes
from knowledge_base_agent.agent.routing import route_after_agent
from knowledge_base_agent.agent.state import AgentState
from knowledge_base_agent.checkpoints.saver import BoundarySaver
from knowledge_base_agent.checkpoints.scope import require
from knowledge_base_agent.llm.client import LLMClient
from knowledge_base_agent.tools.executor import ToolExecutor

logger = logging.getLogger(__name__)


def build_agent_graph(
    client: LLMClient,
    executor: ToolExecutor,
    *,
    checkpoint: BoundarySaver | None = None,
) -> CompiledStateGraph[
    AgentState,
    None,
    AgentState,
    AgentState,
]:
    """原图只接受业务投影适配器，默认不启用持久化。"""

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

    require(checkpoint is None or type(checkpoint) is BoundarySaver)
    compiled = builder.compile() if checkpoint is None else builder.compile(checkpointer=checkpoint)

    logger.debug("Agent graph compiled: nodes=2, fixed_edges=2, conditional_routes=2")

    return compiled

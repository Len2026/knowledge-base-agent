"""
P0 依赖验证测试（只测依赖，不测业务）。

运行方式（项目根目录）：

    # 执行常规依赖测试
    uv run pytest test/test_dependencies.py -v

    # 单独执行耗时较长的模型推理测试
    uv run pytest test/test_dependencies.py -v -m slow

说明：
- 验证核心依赖的安装版本与导入能力。
- MongoDB / Milvus 未配置连接串时自动跳过。
- BGE 模型测试耗时较长，默认不执行。
- 依赖版本以本地验证通过后的项目配置为准。
"""

import importlib
import os
from typing import Any

import pytest

# P0 核心依赖版本
EXPECTED_VERSIONS = {
    "langgraph": "1.2.25",
    "langchain": "1.5.2",
    "langchain-openai": "1.8.6",
    "fastapi": "0.165.1",
    "uvicorn": "0.57.0",
    "pydantic": "2.14.4",
    "pymongo": "4.20.2",
    "pymilvus": "3.0.4",
    "FlagEmbedding": "1.4.2",
    "httpx": "0.29.0",
    "python-dotenv": "1.2.4",
    "tokenizers": "0.23.3",
    "langchain-core": "1.9.2",
    "openai": "3.65.0",
    "httpx2": "2.18.0",
}

# 安装包名与 Python 导入模块名的映射
IMPORT_MODULES = {
    "langgraph": "langgraph.graph",
    "langchain": "langchain",
    "langchain-openai": "langchain_openai",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "pydantic": "pydantic",
    "pymongo": "pymongo",
    "pymilvus": "pymilvus",
    "FlagEmbedding": "FlagEmbedding",
    "httpx": "httpx",
    "python-dotenv": "dotenv",
    "tokenizers": "tokenizers",
    "langchain-core": "langchain_core",
    "openai": "openai",
    "httpx2": "httpx2",
}


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


@pytest.mark.parametrize("package,expected", EXPECTED_VERSIONS.items())
def test_package_version(package: str, expected: str) -> None:
    """验证每个 P0 依赖的实际安装版本。"""
    actual = _version(package)

    assert actual == expected, f"{package} 版本不一致：期望 {expected}，实际 {actual}"


@pytest.mark.parametrize("package,module", IMPORT_MODULES.items())
def test_package_import(package: str, module: str) -> None:
    """验证 P0 核心依赖可以正常导入。"""
    try:
        importlib.import_module(module)
    except Exception as exc:
        pytest.fail(f"{package} 导入失败：{exc}")


def test_langgraph_minimal_graph():
    """LangGraph 最小图：编译 + invoke，value 从 1 变 2。"""
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    class State(TypedDict):
        value: int

    def step(state: State) -> State:
        return {"value": state["value"] + 1}

    builder = StateGraph(State)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    builder.add_edge("step", END)
    graph = builder.compile()

    result = graph.invoke({"value": 1})
    assert result["value"] == 2


def test_chatopenai_construction_no_request():
    """ChatOpenAI 能构造 deepseek-flash 适配器，不发起真实请求。"""
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    model = ChatOpenAI(
        model="deepseek-flash",
        api_key=SecretStr("placeholder"),
        base_url="https://api.deepseek.com",
    )
    assert type(model).__name__ == "ChatOpenAI"


@pytest.mark.skipif(
    not os.getenv("MONGODB_URI"), reason="未配置 MONGODB_URI，跳过 MongoDB 连通测试"
)
def test_mongodb_ping():
    """MongoDB 真实连通：ping 返回 ok: 1。"""
    from pymongo import MongoClient

    client = MongoClient[dict[str, Any]](os.environ["MONGODB_URI"], serverSelectionTimeoutMS=5000)
    result = client.admin.command("ping")
    assert result.get("ok") == 1


@pytest.mark.skipif(not os.getenv("MILVUS_URI"), reason="未配置 MILVUS_URI，跳过 Milvus 连通测试")
def test_milvus_list_collections():
    """Milvus 真实连通：能列出 Collection。"""
    from pymilvus import MilvusClient

    client = MilvusClient(uri=os.environ["MILVUS_URI"], token=os.getenv("MILVUS_TOKEN") or None)
    collections = client.list_collections()
    assert isinstance(collections, list)


def test_torch_info(capsys):
    """只打印 torch / CUDA 信息，不做断言（CPU 和 CUDA 路径都允许）。"""
    import torch

    print(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()}")


@pytest.mark.slow
@pytest.mark.skipif(not os.getenv("BGE_M3"), reason="未配置 BGE_M3，跳过 BGE 模型加载测试")
def test_bge_m3_embedding():
    """BGE-M3 能加载并对一条中文文本生成向量（slow，手动跑）。"""
    import torch
    from FlagEmbedding import BGEM3FlagModel

    # 只有 CUDA 可用时才开半精度，CPU 跑 fp16 会失败
    model = BGEM3FlagModel(os.getenv("BGE_M3"), use_fp16=torch.cuda.is_available())
    output = model.encode(["知识库检索测试"])
    assert output["dense_vecs"].shape[1] > 0


@pytest.mark.slow
@pytest.mark.skipif(not os.getenv("BGE_RERANKER"), reason="未配置 BGE_RERANKER，跳过 Reranker 测试")
def test_bge_reranker():
    """bge-reranker-v2-m3 能加载并对 query-document 打分（slow，手动跑）。"""
    import torch
    from FlagEmbedding import FlagReranker

    reranker = FlagReranker(os.getenv("BGE_RERANKER"), use_fp16=torch.cuda.is_available())
    scores = reranker.compute_score([["什么是知识库？", "知识库是存储文档并支持检索的系统。"]])
    # 单条打分可能返回 float 或单元素 list，两种都接受
    if isinstance(scores, (list, tuple)):
        assert len(scores) == 1
    else:
        assert isinstance(scores, float)

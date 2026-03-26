from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.full_chain_trace import main


if __name__ == "__main__":
    main()

# 它的关联可以分成两块：`关联代码` 和 `关联数据`。

# **关联代码（调用链）**
# 1. 入口脚本  
# [run_full_chain_trace.py](C:/Users/mhss/Desktop/agent/agent_new/scripts/run_full_chain_trace.py:1)  
# 只负责调用 `src.eval.full_chain_trace.main()`。

# 2. 主流程编排  
# [full_chain_trace.py](C:/Users/mhss/Desktop/agent/agent_new/src/eval/full_chain_trace.py:209)  
# 负责：
# - 读参数/配置
# - 初始化 `ContextStore`、`GraphNodes`、`GraphRunner`
# - 按轮执行 `runner.run_turn(...)`
# - 打印每轮 JSON 摘要
# - 写最终日志 JSON

# 3. 图执行框架（LangGraph）
# - [runner.py](C:/Users/mhss/Desktop/agent/agent_new/src/graph/runner.py:17)
# - [edges.py](C:/Users/mhss/Desktop/agent/agent_new/src/graph/edges.py:6)
# - [nodes.py](C:/Users/mhss/Desktop/agent/agent_new/src/graph/nodes.py:94)
# - [state.py](C:/Users/mhss/Desktop/agent/agent_new/src/graph/state.py:6)

# 4. 路由、重写、检索、推理、兜底的实现
# - 路由：[decision.py](C:/Users/mhss/Desktop/agent/agent_new/src/routing/decision.py:47)
# - 重写：[normalizer.py](C:/Users/mhss/Desktop/agent/agent_new/src/rewrite/normalizer.py:114)
# - 检索：[retriever.py](C:/Users/mhss/Desktop/agent/agent_new/src/retrieval/retriever.py:28)
# - 向量库客户端：[chroma_client.py](C:/Users/mhss/Desktop/agent/agent_new/src/retrieval/chroma_client.py:54)
# - Prompt 构造：[prompt_builder.py](C:/Users/mhss/Desktop/agent/agent_new/src/inference/prompt_builder.py:70)
# - 本地模型推理：[model_client.py](C:/Users/mhss/Desktop/agent/agent_new/src/inference/model_client.py:28)
# - MCP 推理服务封装：[model_inference.py](C:/Users/mhss/Desktop/agent/agent_new/src/mcp_tools/model_inference.py:12)
# - 兜底策略：[fallback.py](C:/Users/mhss/Desktop/agent/agent_new/src/agent_fallback/fallback.py:47)

# 5. 会话上下文存储
# [store.py](C:/Users/mhss/Desktop/agent/agent_new/src/context/store.py:19)  
# 在每轮 `End` 节点保存上下文记录，并支持语义召回。

# ---

# **关联数据（读写哪些数据）**
# 1. 配置数据（直接读取）  
# [.env](C:/Users/mhss/Desktop/agent/agent_new/.env:1)  
# 核心配置包括：
# - `MODEL_PATH`
# - `CHROMA_PERSIST_DIR`
# - `CHROMA_COLLECTION_MAIN`
# - `CHROMA_COLLECTION_CONTEXT`
# - `LOG_DIR`
# - 路由/检索阈值等

# 2. 输入问题数据
# - 默认内置测试问题：在 [full_chain_trace.py](C:/Users/mhss/Desktop/agent/agent_new/src/eval/full_chain_trace.py:32)
# - 可选外部问题文件：`--questions-file`（JSON 数组）

# 3. 向量库落盘数据（直接读写）  
# 目录：`C:\Users\mhss\Desktop\agent\agent_new\.chroma`
# - 会话上下文集合：`session_context`（来自 `.env`）
# - 检索主集合：`science_qa_main`（legacy 模式）
# - 分层索引集合（如果启用分层检索）见 [hierarchical_index_builder.py](C:/Users/mhss/Desktop/agent/agent_new/src/ingest/hierarchical_index_builder.py:20)  
# `qa_parent_blocks`、`rag_reasoning_children`、`finetune_question_children`、`finetune_explanation_children`

# 4. 模型文件（按模式读取）
# - `MODEL_PATH=models/finetuned_model`（`.env`）
# - `--model-mode stub` 时不会真实加载大模型，只走 stub/fallback

# 5. 输出日志数据（直接写）
# - 每轮控制台 JSON（单行摘要）
# - 全量结果文件：`logs/full_chain_trace_<session_id>.json`，写入逻辑在 [full_chain_trace.py](C:/Users/mhss/Desktop/agent/agent_new/src/eval/full_chain_trace.py:319)

# ---

# 补一句最关键的：
# `run_full_chain_trace.py` **运行时不直接读取原始 ScienceQA/RAG csv/json 数据集**；它主要依赖的是已经构建好的 `.chroma` 索引和本地模型路径。原始数据集主要在“建索引阶段”使用。

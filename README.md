# Agent New

基于 RAG + LangGraph 的多轮问答/追问/出题系统。

当前版本核心特点：
- 路由（RouteJudgment）优先走大模型 API，失败时规则兜底。
- 代指重写（Rewrite）先规则重写，复杂场景走 API 补偿。
- 推理（Inference）通过 OpenAI 兼容接口 `/chat/completions` 调用远程模型。
- 检索默认使用分层索引（Parent-Child）+ 检索策略（answer/fallback/reject）。

## 1. 项目结构

```text
agent_new/
├─ app/                    # HTTP 服务与静态页面
├─ src/
│  ├─ graph/               # LangGraph 节点与边
│  ├─ routing/             # 路由判断
│  ├─ rewrite/             # 代指重写
│  ├─ retrieval/           # 检索与策略
│  ├─ inference/           # 模型推理调用
│  ├─ ingest/              # 数据加载、切片、建索引
│  └─ eval/                # 评测/压测/trace
├─ data/                   # 数据集目录
├─ models/                 # 本地模型目录（当前主流程不强依赖）
├─ logs/                   # 日志与评测输出
└─ scripts/                # 一键脚本
```

## 2. 环境准备

推荐在 `conda agent` 环境运行，不要在 `base` 环境运行。

### 2.1 初始化依赖

```powershell
cd C:\Users\mhss\Desktop\agent\agent_new
.\scripts\init_project.ps1
```

说明：
- 脚本会优先创建/使用 `.venv` 并安装 `.[dev]`。
- 若不存在 `.env`，会从 `.env.example` 自动复制。

### 2.2 配置 `.env`

至少确认以下字段：

```ini
MODEL_API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_API_KEY=your_key_here
MODEL_API_NAME=qwen-plus-2025-07-28
MODEL_INFERENCE_MODE=local_only
```

`MODEL_INFERENCE_MODE` 说明：
- `local_only`：严格 API 模式，API 失败直接报错。
- `auto`：API 失败时返回降级文本（不中断流程）。
- `stub`：不请求 API，直接返回模拟答案。

### 2.3 下载数据集（开源仓库默认不包含 `data/` 和 `.chroma/`）

本仓库为避免大文件与许可证风险，不提交以下本地产物：
- `data/`（训练/评测数据）
- `.chroma/`（本地向量库）
- `models/`（本地模型权重）

请先下载并放到固定目录，再执行建索引脚本。

数据集下载链接：
- ScienceQA 官方仓库：https://github.com/lupantech/ScienceQA
- ScienceQA（HuggingFace 镜像）：https://huggingface.co/datasets/derek-thomas/ScienceQA
- Scientific QA（RAG 数据来源仓库）：https://github.com/tanik4u/Scientific-Question-Answering

推荐下载方式（PowerShell）：

```powershell
cd C:\Users\mhss\Desktop\agent\agent_new

New-Item -ItemType Directory -Force data\finetune_data | Out-Null
New-Item -ItemType Directory -Force data\rag_data | Out-Null

git clone https://github.com/lupantech/ScienceQA data\finetune_data\ScienceQA-main
git clone https://github.com/tanik4u/Scientific-Question-Answering data\rag_data\RAG-Scientific-Question-Answering-main
```

下载完成后至少应存在以下文件：
- `data/finetune_data/ScienceQA-main/data/scienceqa/problems.json`
- `data/finetune_data/ScienceQA-main/data/scienceqa/pid_splits.json`
- `data/rag_data/RAG-Scientific-Question-Answering-main/Data/train.csv`
- `data/rag_data/RAG-Scientific-Question-Answering-main/Data/val.csv`
- `data/rag_data/RAG-Scientific-Question-Answering-main/Data/test.csv`

## 3. 构建向量索引（首次必须）

### 3.1 推荐：分层索引（当前主流程默认）

```powershell
.\scripts\build_hierarchical_index.ps1 --recreate --batch-size 1024 --verify-limit 2000
```

仅做一致性校验：

```powershell
.\scripts\build_hierarchical_index.ps1 --verify-only --verify-limit 2000
```

### 3.2 兼容：旧版单集合索引

```powershell
.\scripts\build_index.ps1 --recreate --batch-size 256
```

## 4. 启动服务

```powershell
.\scripts\run_dev.ps1
```

服务入口是 `app.simple_server`，默认监听 `http://127.0.0.1:8000`。

健康检查：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

注意：服务每次重启会清空内存中的会话上下文（`ContextStore.reset_all()`）。

## 5. API 使用指南

### 5.1 新建会话

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/session/new -ContentType "application/json" -Body "{}"
```

### 5.2 单轮对话

```powershell
$body = @{
  session_id = "session-demo-001"
  user_question = "上一题为什么选A？"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat/turn -ContentType "application/json" -Body $body
```

返回中重点字段：
- `intent` / `question_type`
- `rewritten_question`
- `route_flow`
- `retrieval.policy.action`
- `final_response`
- `trace`

### 5.3 会话历史与重置

```powershell
Invoke-RestMethod http://127.0.0.1:8000/session/session-demo-001/history
Invoke-RestMethod -Method Post http://127.0.0.1:8000/session/session-demo-001/reset
```

### 5.4 在线评测接口

同步执行：
- `POST /evaluate/route`
- `POST /evaluate/rag`

异步任务：
- `POST /evaluate/route/start`
- `POST /evaluate/rag/start`
- `GET /evaluate/job/{job_id}`
- `POST /evaluate/job/{job_id}/cancel`

## 6. 调试与评测

### 6.1 全链路 Trace

```powershell
.\scripts\run_full_chain_trace.ps1
```

或：

```powershell
python -m src.eval.full_chain_trace --model-mode stub
```

输出文件默认在 `logs/full_chain_trace_<session_id>.json`。

### 6.2 离线评测（路由 + 在线日志统计）

```powershell
.\scripts\run_eval.ps1
```

输出：
- `logs/offline_benchmark.json`
- `logs/online_metrics.json`

### 6.3 压测

```powershell
.\scripts\run_load_test.ps1
```

默认是 `local` 模式，不依赖 HTTP 服务。
若要压 HTTP 接口：

```powershell
python -m src.eval.load_test --mode http --url http://127.0.0.1:8000/chat/turn
```

## 7. 常见问题

### Q1. 为什么会出现检索后拒答？
- 检索策略判定为 `policy.action = reject`（匹配度低）。
- 先检查是否已构建分层索引，再检查输入是否包含足够题干信息。

### Q2. 为什么追问没有被正确改写？
- `follow_up_with_coreference` 需要历史轮次。
- 会话重启后历史会清空，需保证 `session_id` 连续使用。

### Q3. API Key 正确但仍失败？
- `local_only` 模式下 API 异常会直接报错。
- 临时排查可改为 `MODEL_INFERENCE_MODE=auto` 观察降级路径。

## 8. 相关文档

- 状态节点说明：`状态节点介绍.txt`
- 索引构造说明：`数据集切片构造索引逻辑.txt`

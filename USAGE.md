# Usage Guide

`Science QA RAG Platform` 的完整使用说明，覆盖本地运行、数据准备、索引构建、API 调用、评测、Docker 和 Kubernetes 部署。

## 1. 运行前提

- Python `3.10+`
- 建议使用 Windows PowerShell
- 需要可访问的 OpenAI-compatible 模型接口
- 首次完整运行建议预留足够磁盘空间给 `data/` 和 `.chroma/`

## 2. 本地初始化

```powershell
cd C:\Users\mhss\Desktop\agent\agent_new
.\scripts\init_project.ps1
```

这个脚本会：

- 创建 `.venv`
- 安装 `.[dev]` 依赖
- 自动生成 `.env`
- 初始化 `.chroma` 和 `logs`

## 3. 环境变量说明

最小必填配置如下：

```ini
MODEL_API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_API_KEY=your_key_here
MODEL_API_NAME=qwen-turbo
MODEL_INFERENCE_MODE=local_only
```

关键变量说明：

- `MODEL_INFERENCE_MODE=local_only`：严格依赖远程模型，失败直接报错。
- `MODEL_INFERENCE_MODE=auto`：模型失败时走降级文本，方便联调。
- `MODEL_INFERENCE_MODE=stub`：完全不请求模型，适合 UI、链路和部署验证。
- `CHROMA_CLIENT_MODE=local`：直接使用本地 `.chroma`。
- `CHROMA_CLIENT_MODE=http`：通过 HTTP 访问独立 Chroma 服务。

推荐模型：

- `qwen-turbo`
- `qwen-long`

## 4. 数据准备

仓库不会提交这些本地产物：

- `data/`
- `.chroma/`
- `models/`

准备目录并下载数据：

```powershell
New-Item -ItemType Directory -Force data\finetune_data | Out-Null
New-Item -ItemType Directory -Force data\rag_data | Out-Null

git clone https://github.com/lupantech/ScienceQA data\finetune_data\ScienceQA-main
git clone https://github.com/tanik4u/Scientific-Question-Answering data\rag_data\RAG-Scientific-Question-Answering-main
```

最低需要存在的文件：

- `data/finetune_data/ScienceQA-main/data/scienceqa/problems.json`
- `data/finetune_data/ScienceQA-main/data/scienceqa/pid_splits.json`
- `data/rag_data/RAG-Scientific-Question-Answering-main/Data/train.csv`
- `data/rag_data/RAG-Scientific-Question-Answering-main/Data/val.csv`
- `data/rag_data/RAG-Scientific-Question-Answering-main/Data/test.csv`

## 5. 构建索引

推荐使用当前主流程默认的分层索引：

```powershell
.\scripts\build_hierarchical_index.ps1 --recreate --batch-size 1024 --verify-limit 2000
```

只做一致性校验：

```powershell
.\scripts\build_hierarchical_index.ps1 --verify-only --verify-limit 2000
```

旧版单集合索引仍可用：

```powershell
.\scripts\build_index.ps1 --recreate --batch-size 256
```

## 6. 启动本地服务

```powershell
.\scripts\run_dev.ps1
```

默认地址：

- `http://127.0.0.1:8000/`
- `http://127.0.0.1:8000/eval`
- `http://127.0.0.1:8000/data`

检查服务状态：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/live
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

## 7. API 使用

### 7.1 新建会话

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/session/new -ContentType "application/json" -Body "{}"
```

### 7.2 单轮对话

```powershell
$body = @{
  session_id = "session-demo-001"
  user_question = "上一题为什么选A？"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat/turn -ContentType "application/json" -Body $body
```

重点返回字段：

- `intent`
- `question_type`
- `rewritten_question`
- `route_flow`
- `retrieval.policy.action`
- `final_response`
- `trace`

### 7.3 查看历史和重置会话

```powershell
Invoke-RestMethod http://127.0.0.1:8000/session/session-demo-001/history
Invoke-RestMethod -Method Post http://127.0.0.1:8000/session/session-demo-001/reset
```

## 8. 评测与调试

### 8.1 全链路 Trace

```powershell
.\scripts\run_full_chain_trace.ps1
```

或：

```powershell
python -m src.eval.full_chain_trace --model-mode stub
```

输出默认位于 `logs/full_chain_trace_<session_id>.json`。

### 8.2 离线评测

```powershell
.\scripts\run_eval.ps1
```

输出文件：

- `logs/offline_benchmark.json`
- `logs/online_metrics.json`

### 8.3 压测

```powershell
.\scripts\run_load_test.ps1
```

直接压 HTTP 接口：

```powershell
python -m src.eval.load_test --mode http --url http://127.0.0.1:8000/chat/turn
```

### 8.4 在线评测接口

同步接口：

- `POST /evaluate/route`
- `POST /evaluate/rag`
- `POST /evaluate/full`
- `POST /evaluate/infra`

异步接口：

- `POST /evaluate/route/start`
- `POST /evaluate/rag/start`
- `POST /evaluate/full/start`
- `POST /evaluate/infra/start`
- `GET /evaluate/job/{job_id}`
- `POST /evaluate/job/{job_id}/cancel`
- `GET /evaluate/latest`
- `GET /evaluate/latest/by-type`

## 9. Docker 使用

复制环境变量并启动：

```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
docker compose up -d --build
```

查看服务：

```powershell
docker compose ps
docker compose logs -f rag-api
docker compose logs -f vector-store
```

容器模式默认使用：

- `rag-api`：无状态应用服务
- `vector-store`：独立 Chroma 持久化服务
- `CHROMA_CLIENT_MODE=http`

详细说明见 [DOCKER_DEPLOY.md](DOCKER_DEPLOY.md)。

## 10. Kubernetes 与 Helm

Kubernetes 清单在 `k8s/`，Helm Chart 在 `helm/rag-qa/`。

直接应用清单：

```bash
kubectl apply -k k8s/
```

Helm 部署示例：

```bash
helm upgrade --install rag-qa ./helm/rag-qa \
  --namespace rag-qa \
  --create-namespace \
  -f helm/rag-qa/values.yaml \
  -f helm/rag-qa/values-staging.yaml
```

部署后建议检查：

```bash
kubectl -n rag-qa get pods
kubectl -n rag-qa get svc
kubectl -n rag-qa get ingress
kubectl -n rag-qa get hpa
```

## 11. 常见问题

### 检索后拒答

- 先确认已经构建分层索引
- 再检查输入是否包含足够题干信息
- 观察返回中的 `retrieval.policy.action`

### 追问没有正确改写

- `follow_up_with_coreference` 依赖历史轮次
- 保持 `session_id` 连续，不要每轮都新建

### API Key 正确但仍然失败

- `local_only` 模式下异常会直接抛出
- 可以先切到 `MODEL_INFERENCE_MODE=auto` 观察降级路径

### Docker 或 K8s 验证失败

- 先把 `MODEL_INFERENCE_MODE` 设为 `stub`
- 确认 `CHROMA_CLIENT_MODE` 与部署方式一致
- 容器模式建议关闭文件日志：`LOG_FILE_ENABLED=false`

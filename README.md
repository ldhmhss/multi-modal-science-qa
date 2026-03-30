# Science QA RAG Platform

面向 `ScienceQA` / `Scientific QA` 数据集的 RAG 问答与评测平台，基于 `LangGraph + Chroma + OpenAI-compatible API` 构建，覆盖多轮问答、追问改写、分层检索、在线评测，以及 Docker / Kubernetes / Helm 部署链路。

这个仓库现在已经不再只是一个“multi-modal science qa”实验，而更接近一个可本地运行、可容器化部署、可做评测回归的 `Science QA RAG Platform`。如果要同步调整 GitHub 仓库名，推荐使用 `science-qa-rag-platform`。

## 项目能力

- 多轮对话问答：支持会话历史、追问代指改写、按意图选择检索或生成链路。
- RAG 检索：默认使用 Parent-Child 分层索引，带检索阈值和 `answer / fallback / reject` 策略。
- 模型接入：通过 OpenAI 兼容接口调用远程模型，支持 `local_only / auto / stub` 三种推理模式。
- 评测体系：内置路由评测、RAG 评测、全链路评测、压测和基础设施评估。
- 工程化部署：提供 Docker Compose、Kubernetes 清单、Helm Chart 和 GitHub Actions 流水线。

## 仓库结构

```text
agent_new/
├─ app/                    # HTTP 服务入口、CLI、静态页面
├─ src/
│  ├─ graph/               # LangGraph 编排与状态流转
│  ├─ routing/             # 意图与题型判断
│  ├─ rewrite/             # 追问代指改写
│  ├─ retrieval/           # Chroma 检索、策略与重排
│  ├─ inference/           # 模型调用与提示构造
│  ├─ ingest/              # 数据加载、切片、建索引
│  └─ eval/                # 离线评测、在线评测、压测、基础设施评估
├─ scripts/                # PowerShell 启动与运维脚本
├─ k8s/                    # Kubernetes 清单
├─ helm/rag-qa/            # Helm Chart
├─ DOCKER_DEPLOY.md        # Docker 部署说明
└─ USAGE.md                # 详细使用说明
```

## 快速开始

### 1. 初始化环境

```powershell
cd C:\Users\mhss\Desktop\agent\agent_new
.\scripts\init_project.ps1
```

脚本会创建 `.venv`、安装 `.[dev]` 依赖，并在缺少 `.env` 时自动从 `.env.example` 复制。

### 2. 配置模型访问

至少确认这些配置：

```ini
MODEL_API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_API_KEY=your_key_here
MODEL_API_NAME=qwen-turbo
MODEL_INFERENCE_MODE=local_only
```

推荐纯文本模型：

- `qwen-turbo`：默认推荐，适合路由、改写和标准 RAG 问答。
- `qwen-long`：更适合长上下文场景。

### 3. 下载数据集

开源仓库默认不包含 `data/`、`.chroma/`、`models/` 等大文件产物。先准备目录：

```powershell
New-Item -ItemType Directory -Force data\finetune_data | Out-Null
New-Item -ItemType Directory -Force data\rag_data | Out-Null

git clone https://github.com/lupantech/ScienceQA data\finetune_data\ScienceQA-main
git clone https://github.com/tanik4u/Scientific-Question-Answering data\rag_data\RAG-Scientific-Question-Answering-main
```

### 4. 构建分层索引

```powershell
.\scripts\build_hierarchical_index.ps1 --recreate --batch-size 1024 --verify-limit 2000
```

### 5. 启动服务

```powershell
.\scripts\run_dev.ps1
```

服务默认监听 `http://127.0.0.1:8000`。

## 常用入口

- Web 首页：`GET /`
- 评测页：`GET /eval`
- 数据样例页：`GET /data`
- 健康检查：`GET /health`
- 就绪检查：`GET /ready`
- 存活检查：`GET /live`
- Prometheus 指标：`GET /metrics`
- 对话接口：`POST /chat/turn`

## 文档导航

- [USAGE.md](USAGE.md)：完整使用说明，包括本地运行、API 调用、评测、Docker/K8s。
- [DOCKER_DEPLOY.md](DOCKER_DEPLOY.md)：Docker Compose 部署说明。
- [k8s/README.md](k8s/README.md)：Kubernetes 部署说明。
- [helm/rag-qa/README.md](helm/rag-qa/README.md)：Helm 部署说明。
- `状态节点介绍.txt`：状态节点和链路说明。
- `数据集切片构造索引逻辑.txt`：索引构建逻辑说明。

## 评测与工程化

- 路由评测：`POST /evaluate/route` 或 `POST /evaluate/route/start`
- RAG 评测：`POST /evaluate/rag` 或 `POST /evaluate/rag/start`
- 全链路评测：`POST /evaluate/full` 或 `POST /evaluate/full/start`
- 基础设施评测：`POST /evaluate/infra` 或 `POST /evaluate/infra/start`
- 最新结果：`GET /evaluate/latest`

部署资产已包含：

- `docker-compose.yml`：`rag-api + vector-store` 双服务拆分
- `k8s/`：Deployment、StatefulSet、PVC、Ingress、HPA、PDB、ServiceMonitor、索引 Job/CronJob
- `helm/rag-qa/`：按环境 values 的 Helm Chart
- `.github/workflows/ci-cd.yaml`：构建镜像并执行 Helm 部署

## 使用建议

- 如果是第一次跑通项目，优先走“本地 Python + `.venv` + 分层索引”这一条链路。
- 如果准备对外演示或做稳定运行，优先使用 Docker Compose。
- 如果要做生产化部署、弹性伸缩和监控接入，再使用 `k8s/` 或 Helm。

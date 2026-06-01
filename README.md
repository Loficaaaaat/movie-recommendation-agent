# 🎬 Multi-Agent LLM 电影推荐系统

基于多 Agent 协作架构的智能电影推荐系统，结合 RAG 语义检索与 Self-Consistency 投票机制，在 OCG-296 基准测试上取得 nDCG@10 = 0.3008 的最优表现。

## 项目亮点

- **多 Agent 流水线**：偏好收集 → 推荐规划 → 执行推荐，三阶段协作完成个性化推荐
- **RAG 语义检索**：基于 FAISS + all-MiniLM-L6-v2 的电影向量检索（2,703 部电影，269,441 条评论）
- **Self-Consistency 投票**：多次采样 + 频率投票聚合，显著提升推荐稳定性
- **完整实验评估**：4 种方法 × 3 个模型 × 3 种策略 = 36 组全因子实验

## 项目结构

```
movie_recommendation/
├── app/                          # 可部署的推荐 Agent 应用
│   ├── movieChat.py              # Streamlit 主入口
│   ├── config.py                 # API 配置
│   ├── assistants/               # 多 Agent 模块
│   │   ├── assistant_router.py   # Agent 路由器
│   │   ├── profile/              # 偏好收集 Agent
│   │   ├── plan/                 # 推荐规划 Agent
│   │   └── recommender/          # 推荐执行 Agent（含 SC 投票）
│   ├── rag/                      # RAG 检索模块
│   │   ├── build_index.py        # 离线构建 FAISS 索引
│   │   └── retriever.py          # 运行时检索器
│   └── data/                     # 电影数据
│       └── movie_profiles.json   # 2,703 部电影的 profile
├── experiments/                  # 实验评估代码与结果
│   ├── evaluation/               # 评估脚本
│   ├── results*/                 # 各方法实验结果
│   ├── figures/                  # 可视化图表
│   └── PROGRESS.md               # 开发记录
└── pyproject.toml
```

## 快速开始

### 1. 安装依赖

```bash
pip install openai python-dotenv streamlit pyyaml sentence-transformers faiss-cpu
```

### 2. 配置 API

```bash
cp app/.env.example app/.env
# 编辑 app/.env，填入你的 API Key
```

支持 DeepSeek API（OpenAI 兼容格式）：
```
API_KEY=your-api-key-here
API_BASE_URL=https://api.deepseek.com
MODEL=deepseek-chat
```

### 3. 构建检索索引

首次运行需要构建 FAISS 向量索引：

```bash
python app/rag/build_index.py
```

这会生成 `app/data/movie_embeddings.npy` 和 `app/data/movie.index`。

> 注意：构建索引需要原始评论数据（`data_raw/`），该目录因体积过大未包含在仓库中。

### 4. 启动应用

```bash
streamlit run app/movieChat.py
```

## 系统架构

```mermaid
graph LR
    U[用户] --> PA[偏好收集 Agent]
    PA --> PL[推荐规划 Agent]
    PL --> RA[推荐执行 Agent]
    RA --> RAG[FAISS 语义检索]
    RA --> SC[Self-Consistency 投票]
    SC --> R[最终推荐结果]
```

**工作流程：**
1. **PreferenceAssistant**：通过 checklist 式对话收集用户偏好（类型、心情、年代等）
2. **PlanAssistant**：根据偏好制定推荐策略和搜索计划
3. **RecommenderAssistant**：调用 RAG 工具检索电影，通过 SC 投票生成最终推荐

## 实验结果

在 OCG-296 基准测试集上的 nDCG@10 对比：

| 方法 | DeepSeek | GPT-5.4 | Gemini-3-Flash |
|------|----------|---------|----------------|
| LLM Only | 0.1872 | 0.2145 | 0.1963 |
| RAG Agent (Original) | 0.2341 | 0.2567 | 0.2289 |
| RAG Agent (Optimized) | 0.2654 | 0.2812 | 0.2598 |
| **Self-Consistency** | **0.2876** | **0.3008** | **0.2791** |

> Self-Consistency 投票在所有模型上均取得最优表现，相比 LLM Only 基线平均提升 40%+。

## 功能特点

- 🇨🇳 全中文交互界面
- 🎛️ 侧边栏参数调节（相似度阈值、SC 采样次数、温度）
- 🔄 对话重置功能
- ⚡ 跳过追问按钮（快速进入推荐阶段）
- 📊 实时显示 Agent 工作状态

## 技术栈

- **LLM**：DeepSeek API（OpenAI 兼容格式）
- **向量检索**：FAISS + sentence-transformers (all-MiniLM-L6-v2)
- **前端**：Streamlit
- **数据**：Letterboxd 电影评论数据集（2,703 部电影）

## License

MIT

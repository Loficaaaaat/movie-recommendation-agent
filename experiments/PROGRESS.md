# 电影推荐 Agent 开发记录

## 项目概述
基于 wildfire_prototype 框架，搭建一个基于 Letterboxd 用户评论的电影推荐 Agent。

- **LLM 后端**：DeepSeek API（OpenAI 兼容格式）
- **UI 框架**：Streamlit
- **架构**：3 阶段多 Agent 流水线（偏好收集 → 推荐计划 → 执行推荐）
- **数据**：2,703 部电影，269,441 条 Letterboxd 用户评论

---

## 阶段一：框架搭建（已完成）

### 做了什么
1. 参考 wildfire_prototype 的多 Agent 架构，创建了 movie_recommendation 项目
2. 三阶段 Agent 设计：
   - **PreferenceAssistant**：收集用户的电影偏好（喜欢的类型、心情、最爱的电影等）
   - **PlanAssistant**：根据偏好制定推荐计划
   - **RecommenderAssistant**：执行推荐计划，调用工具检索电影
3. 接入 DeepSeek API 作为 LLM 后端
4. Streamlit 前端 UI，支持对话历史和反馈收集

### 当时的问题
- 工具函数（tools.py）都是占位符，返回 TODO 字符串
- 没有真实数据支撑推荐

---

## 阶段二：数据分析（已完成）

### 数据概况
- **来源**：review整合/ 文件夹，包含 5 个子文件夹
- **规模**：2,703 个 CSV 文件，269,441 条评论
- **格式**：每个 CSV 有 3 列 —— index、rating（0.5-5.0）、review_text
- **文件名格式**：`电影名_年份_letterboxd_reviews.csv`
- **数据质量**：无跨文件夹重复，95.4% 的评论有评分，均分 3.72

### 年代分布
| 年代 | 电影数 |
|------|--------|
| 1920s | 10 |
| 1930s | 27 |
| 1940s | 53 |
| 1950s | 80 |
| 1960s | 120 |
| 1970s | 199 |
| 1980s | 382 |
| 1990s | 523 |
| 2000s | 845 |
| 2010s | 463 |

---

## 阶段三：RAG 检索系统搭建（进行中）

### 方案设计
采用**电影级 Profile + 向量检索**方案：

1. **预处理**（离线，只做一次）：
   - 遍历 2,703 个 CSV 文件
   - 每部电影提取：标题、年份、均分、评论数、抽样评论文本
   - 将电影信息拼接成一段描述文本
   - 用 sentence-transformers 生成 embedding 向量
   - 存入 FAISS 向量索引

2. **运行时检索**：
   - 用户表达偏好 → Agent 调用工具
   - 工具将查询文本 embedding → FAISS 检索 top-k 最相似电影
   - 返回电影信息给 LLM 做推荐

3. **具体评论查看**：
   - 用户对某部电影感兴趣 → 直接读取该电影的 CSV 文件
   - 不需要对 27 万条评论做向量化

### 为什么选这个方案
- 只需嵌入 2,703 条电影 profile（而非 27 万条评论），轻量快速
- 支持语义搜索（如"温暖治愈的电影"）
- 依赖简单：sentence-transformers + faiss-cpu，不需要 GPU

### 技术依赖
- `sentence-transformers`：生成文本 embedding
- `faiss-cpu`：向量相似度检索
- embedding 模型：`all-MiniLM-L6-v2`（轻量，384 维）

### 实施步骤

#### Step 1: 安装依赖
```bash
pip3 install sentence-transformers faiss-cpu
```
- `sentence-transformers`：Hugging Face 的文本嵌入库，使用 `all-MiniLM-L6-v2` 模型（384维，90MB）
- `faiss-cpu`：Facebook 开源的向量检索库，支持高效相似度搜索

#### Step 2: 创建 RAG 模块 (`src/rag/`)

**`build_index.py`** — 离线预处理脚本（只需运行一次）：
1. 扫描 `review整合/` 下所有子文件夹，收集 2,703 个 CSV 文件
2. 每部电影提取：标题、年份、均分、评论数
3. 每部电影随机抽样 10 条评论（每条截断 500 字符），拼接成 profile 文本
4. 用 `all-MiniLM-L6-v2` 将 2,703 段 profile 文本编码为 384 维向量
5. 向量归一化后存入 FAISS IndexFlatIP（内积 = 余弦相似度）
6. 输出三个文件到 `data/` 目录：
   - `movie.index`：FAISS 索引文件
   - `movie_embeddings.npy`：原始向量矩阵（用于相似电影查找）
   - `movie_profiles.json`：电影元数据（标题、年份、评分、文件路径）

运行方式：
```bash
cd movie_recommendation
python3 -m src.rag.build_index
```

**`retriever.py`** — 运行时检索模块（单例模式）：
- `MovieRetriever.get_instance()`：单例，避免重复加载模型和索引
- `search(query, top_k)`：语义搜索，将查询文本编码后在 FAISS 中检索最相似的电影
- `find_by_title(title)`：按标题精确/模糊查找电影 profile
- `get_reviews(title, max_reviews)`：读取指定电影的原始 CSV 评论
- `get_similar_movies(title, top_k)`：用该电影的预计算向量在 FAISS 中找相似电影

#### Step 3: 集成到推荐工具 (`tools.py`)

将 4 个占位符函数替换为真实实现：

| 工具函数 | 功能 | 实现方式 |
|---------|------|---------|
| `search_by_genre(genre, mood)` | 按类型/心情搜索电影 | 语义搜索：将 genre+mood 编码后 FAISS 检索 |
| `search_similar_movies(movie_title)` | 找相似电影 | 用该电影的预计算向量在 FAISS 中查找最近邻 |
| `get_movie_details(movie_title)` | 获取电影详情 | 标题查找 profile + 读取 CSV 中的评论摘要 |
| `search_reviews(movie_title)` | 查看用户评论 | 直接读取对应 CSV 文件，返回评分最高的评论 |

#### Step 4: 测试验证

测试结果示例：
- 搜索 "warm heartfelt feel-good movies" → The Perks of Being a Wallflower, The Royal Tenenbaums...
- 搜索 "dark psychological thriller" → The VVitch, Die Tür, Chugyeogja...
- The Godfather 的最相似电影 → The Godfather Part II (sim=0.71), Donnie Brasco, Dog Day Afternoon
- 工具函数全部测试通过，返回格式化的结果字符串

---

## 阶段四：评测（已完成）

### 测试集
- **OCG-296**：296 条来自 Reddit 的真实电影推荐请求
- 每条请求有 ground truth（社区用户实际推荐的电影列表）
- 平均每条有 21.8 部 ground truth 电影
- 候选池：7,928 部 IMDB 电影，用 rapidfuzz 做模糊匹配对齐

### 评测指标
- **Precision@10**：推荐的 10 部中有多少命中了 ground truth
- **Recall@10**：ground truth 中有多少被推荐出来
- **NDCG@10**：命中的电影排名质量（越靠前越好）

### 评测方案

**方案 A：RAG Only**（纯向量检索）
- 流程：用户请求 → embedding → FAISS 检索 top-10 → 直接作为推荐结果
- 脚本：`src/evaluation/eval_rag.py`

**方案 B：RAG + LLM**（完整 pipeline）
- 流程：用户请求 → RAG 检索 30 个候选 → DeepSeek LLM 从候选中选择并推荐 10 部
- 脚本：`src/evaluation/eval_rag_llm.py`
- LLM 负责理解用户意图、筛选候选、排序推荐

### 评测结果

| 指标 | RAG Only | RAG + LLM | 提升幅度 |
|------|----------|-----------|---------|
| **Precision@10** | 0.0604 | 0.1584 | **+162%** |
| **Recall@10** | 0.0356 | 0.0916 | **+157%** |
| **NDCG@10** | 0.0716 | 0.1696 | **+137%** |

### 结论
- 加入 LLM 后，三个指标全面提升 137%-162%
- LLM 的作用：理解用户叙事意图，从 RAG 候选中精选最匹配的电影，同时补充自身知识
- RAG 提供了数据支撑（评论、评分），LLM 提供了理解能力 —— 两者缺一不可

### 可视化输出
- `evaluation_results/comparison_bar.png`：对比柱状图
- `evaluation_results/comparison_distribution.png`：分数分布对比图

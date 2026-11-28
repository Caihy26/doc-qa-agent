# 文档问答 Agent（RAG + Function Calling）

把一堆文档丢进去，用自然语言提问，答案**带原文出处**；问到时间、算术、业务数据时，模型会自己去**调工具**而不是瞎猜。

- 不配 API Key 也能跑：内置 `MockLLM`（离线规则），整条链路可演示、可测试
- 向量库双实现：装了 Chroma 用 Chroma，没装自动退回内置 numpy 检索
- 三层可替换：`文档读取 → 切块 → 向量化 → 检索 → 模型 → 工具`，换任何一层不影响其它层
- 核心链路有离线自测（25 项断言，不联网、不花钱）
```
                     ┌──────────────┐
   用户问题 ─────────▶│  向量检索     │  top-k 片段（带来源 + 章节 + 相似度）
                     └──────┬───────┘
                            │ 拼进 system 提示
                     ┌──────▼───────┐
                     │   大模型      │◀─── 3 个工具的 JSON Schema
                     └──────┬───────┘
             要工具？ ──────┤
                │是          │否
        ┌───────▼────────┐   │
        │ 执行工具        │   │
        │ 失败也回填错误   │   │
        └───────┬────────┘   │
                └──▶ 再问一次 ┘
                        │
                 ┌──────▼───────┐
                 │ 答案 + 出处   │
                 └──────────────┘
```

---

## 快速开始

**Windows 用户（最省事）**：双击 `启动网页版.bat` —— 自动检查依赖、建索引、开浏览器。
只想在终端聊天就双击 `命令行问答.bat`。

手动跑：

```bash
# 1. 装依赖
pip install -r requirements.txt

# 2. 自检（会告诉你缺什么、当前是什么模式）
python check_env.py

# 3. 建索引（默认把 data/ 下所有文档读进来）
python run_build_index.py

# 4. 随便挑一种方式聊
python run_chat.py                       # 命令行
uvicorn src.api:app --port 8000          # API（带 SSE 流式）
streamlit run src/ui.py                  # 网页界面
```

跑自测：

```bash
python tests/test_pipeline.py
```

## 接真模型

```bash
copy .env.example .env      # Windows
# 编辑 .env，填三行即可
```

```ini
LLM_PROVIDER=deepseek
LLM_API_BASE=https://api.deepseek.com/v1
LLM_API_KEY=sk-你的key
LLM_MODEL=deepseek-chat
```

OpenAI、通义千问、任何 OpenAI 兼容网关都行 —— 只改 `LLM_API_BASE` 和 `LLM_MODEL`。
想提升检索质量，再把 `EMBED_PROVIDER=api` 并填 `EMBED_MODEL`（如 `text-embedding-3-small`）。

---

## 目录结构

```
项目一/
├─ src/
│  ├─ config.py       配置：全部走环境变量，代码里没有密钥
│  ├─ loader.py       文档读取：md/txt/docx/pdf → 带标题结构的纯文本
│  ├─ chunking.py     切块：先按标题层级切 section，再按句子标点装块（带重叠）
│  ├─ embeddings.py   向量化：local 哈希向量（离线） / api 向量
│  ├─ store.py        向量库：Chroma / 内置 numpy 余弦检索
│  ├─ tools.py        3 个工具：时间、计算（ast 白名单）、SQLite 只读查询
│  ├─ llm.py          模型：MockLLM（规则） / OpenAICompatLLM（真模型 + 流式）
│  ├─ agent.py        编排：检索 → 拼上下文 → 工具循环 → 出答案
│  ├─ api.py          FastAPI：/chat（一次性）+ /chat/stream（SSE）
│  └─ ui.py           Streamlit：上传、对话、展开看来源和工具调用
├─ data/              放你的文档（自带一份示例知识库）
├─ index/             索引落盘位置（可重建，已 gitignore）
├─ tests/             离线自测
├─ run_build_index.py 建索引
├─ run_chat.py        命令行问答
└─ check_env.py       环境自检
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 + 当前索引统计 |
| POST | `/chat` | 一次性返回 `{answer, sources, tool_trace}` |
| POST | `/chat/stream` | SSE 流式，事件类型 `sources / tool / delta / done / error` |
| POST | `/ingest` | 重建索引，body `{"path": "data"}` |
| POST | `/upload` | 上传单个文档并重建索引 |

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"部署分几步？"}'
```

## 三个工具

| 工具 | 用途 | 安全处理 |
| --- | --- | --- |
| `get_current_time` | 当前时间、星期几 | 白名单时区，不合法就返回错误而不是崩 |
| `calculate` | 四则运算 | `ast` 解析 + 运算符白名单，**不 eval** |
| `query_local_data` | 查 SQLite（orders / customers） | 只允许单条 SELECT，`mode=ro` 只读打开 |

## 检索评测

```bash
python tools/eval_retrieval.py
```

12 条标注问题，对比「固定长度硬切」和「两级切块」，向量化与检索参数完全相同：

| 策略 | 块数 | hit@1 | hit@4 | 块完整率 |
| --- | --- | --- | --- | --- |
| 固定长度硬切（400 字） | 5 | 75% | 100% | 20% |
| 两级切块（标题 + 句子） | 12 | 75% | 100% | 100% |

**结论（跑出来的，不是猜的）**：块完整率 20% → 100% —— 硬切下 80% 的块是半句话；
但 hit@1 / hit@4 完全没有提升。说明**在短文档上检索命中率不是瓶颈，块完整性才是**，
而这个结果和"按标题切块一定能提升命中率"的直觉是相反的。
（逐题明细保存在本地 `docs/评测结果.md`）

## 两阶段检索（Rerank）

向量检索是**双塔**结构：问题和文档各自独立编码再算距离，两者没见过面 —— 所以只能判断"大概相关"，
判断不了"这段到底解不解决这个问题"。Rerank 就是把问题与候选**拼在一起**交给模型逐字judge，
只处理粗排留下的 15 个候选，成本和延迟都可控。

```ini
# .env
RERANK=llm              # none（只做向量检索）| rule（规则打分，免费）| llm（大模型精排）
RERANK_CANDIDATES=15    # 粗排先取多少个交给精排
```

`python tools/eval_rerank.py` 的实测：

| 模式 | 标准问法 hit@1 | 口语化问法 hit@1 | 单题耗时 |
| --- | --- | --- | --- |
| 不做精排 | 75% | 33% | 0 ms |
| 规则精排 | 92% | **33%** | 0 ms |
| LLM 精排 | 92% | **83%** | ~500 ms |

两个结论值得记住：

1. **规则精排治不了口语化** —— 它还在比字面，而"怎么装"和"部署"字面毫无交集，只有大模型懂同义
2. **要分清「排不准」和「召不回」** —— 口语化那组 `hit@4=100%` 但 `hit@1=33%`，
   说明召回到了只是排得烂，Rerank 能治；如果 `hit@4` 本身就低，那是压根没搜到，得上 query 改写

代价：+500 ms、约半分钱/题、`temperature` 必须为 0（否则排序不可复现）。
（完整数据保存在本地 `docs/rerank评测.md`）

## 换向量库：改一行配置，代码零改动

```ini
# .env
STORE_BACKEND=chroma    # auto（默认，优先 chroma）| simple | chroma
```

`python tools/compare_store.py` 的实测（同一批 12 个问题、同一份索引）：

| 实现 | 建索引 | 单次查询 | top-4 结果一致 |
| --- | --- | --- | --- |
| SimpleStore（numpy） | 0.00s | 0.0 ms | — |
| ChromaStore | 0.08s | 3.3 ms | 11/12 |

11/12 的 top-4 完全相同；剩下一题的差异只出现在**相似度都是 0.0000 的无关块**上（HNSW 近似搜索
挑了个不同的 0 分块），对答案没有影响。

反直觉但重要的一点：**只有 12 条向量时 numpy 反而更快**——Chroma 每次查询要过客户端、序列化、
图遍历，固定开销比计算本身还大。**Chroma 的价值要到上万条向量才体现**（那时逐条比对是 O(N)，
必须靠 ANN 索引）。所以别为了用数据库而用数据库。

切换到 Chroma 需要改代码吗？**不需要。** `src/` 下一行没动，只改了 `.env` 一行。

> 装 chromadb 有个坑：它会把 `protobuf` 升到 7.x，而 streamlit 要求 `<7`，网页会直接起不来。
> `requirements.txt` 里已经用 `protobuf>=5,<7` 钉死 —— 删了这个约束，Streamlit 会直接起不来。

## 设计取舍

| 决策 | 为什么 |
| --- | --- |
| 切块不用固定长度 | 中文按字数硬切会把句子切断，检索到的块语义残缺，模型答出来就串。先按标题切 section 再按句子装块，块自带章节信息，还能做出处 |
| 向量化做成接口，默认用哈希向量 | 离线可跑、零模型下载；接 API embedding 时只换一个类，上层零改动。代价是语义泛化弱于真 embedding，这个取舍要在文档里写清楚而不是藏起来 |
| Chroma 自己算向量传进去 | chromadb 默认会下载 onnx MiniLM（几百 MB、要联网）；自带向量可完全离线，启动也快 |
| MockLLM 不是凑数 | 没 Key 也能演示、能在 CI 里跑断言、能定位"是模型的问题还是我代码的问题" |
| 工具异常不抛出，回填给模型 | 单次工具失败不该炸掉整轮对话，模型能自己换参数重试 —— 这是 agent 比单次问答耐操的地方 |
| SSE 加 `X-Accel-Buffering: no` | 不加这个 Nginx 会缓冲整个响应，前端就看不到逐字输出 |

## 已知限制

- 默认的 local 哈希向量只做**词面匹配**，问法和原文用词差太远会漏（比如原文写"初始化数据库"、你问"环境怎么搭"）。接 API embedding 可缓解
- 索引是全量重建，文档多了应该改增量更新
- MockLLM 的 SQL 生成是关键词映射，只覆盖示例库的几种问法；真模型会自己写 SQL
- 没有做鉴权 / 限流，只适合本地或内网演示

---


# 材料文献信息提取 & RAG 问答助手

面向材料科学英文文献的 **结构化信息提取 + 跨语言本地 RAG 问答 + 定量评测与错例分析** 项目（Windows 纯 CPU 即可流畅运行）。

> **项目背景**：针对科研中英文材料论文阅读耗时、工艺参数与性能数据分散的问题，构建从 PDF 解析、结构化入表、跨语言向量检索到可溯源网页交互的完整 AI 应用工程闭环。

---

## 核心功能

1. **文献结构化提取（Phase 1）**
   - 使用 `PyMuPDF` 批量解析 5 篇开源材料学论文（涵盖 NiO 空穴传输层、单晶 NMC811 锂电正极、Zr-Nb-Ti-V-Hf 高熵合金、LAGP 固态电解质、Sm 掺杂 BiCuSeO 热电材料）。
   - 通过大模型强制 JSON 模式（`response_format={"type": "json_object"}`、`temperature=0.1`）精准提取「材料名称、工艺参数、关键性能」字段。
   - 加入 `try...except` 容错与 `Pandas` `utf-8-sig` 编码导出，生成 Excel 可直接打开的 `output/papers_summary.csv`。

2. **本地跨语言 RAG 问答（Phase 2）**
   - **文本切分（Chunking）**：按 `chunk_size=1000`、`overlap=200` 对 5 篇论文切出 **616** 个带文件名与页码出处的文本块（`output/chunks.json`）。
   - **跨语言向量检索**：采用 `BAAI/bge-m3` 嵌入模型（1024 维）构建本地 NumPy 向量库（`output/embeddings.npy`），支持中文提问、毫秒级余弦相似度检索英文原文。
   - **防幻觉溯源作答**：调用阿里云百炼 `qwen-max`，约束严格依据检索片段回答并标明 `[文件名 第x页]`，未命中片段时诚实拒答。

3. **20 题定量评测与错例分析（Phase 2）**
   - 基于 5 篇论文原文构建 **20 道评测集**（`data/eval_20.json`：18 道工艺/性能数值细节题 + 2 道论文未提及的防幻觉拒答题）。
   - 采用 **LLM-as-a-Judge**（`qwen-max`，`temperature=0.0`）自动打分，对比三种方案准确率：

   | 评测方案 | 答对题数 | 准确率 | 说明 |
   | :--- | :---: | :---: | :--- |
   | **直接问大模型** (`qwen-max`) | 2 / 20 | **10.0%** | 18 道文献细节题全部无法回答（仅 2 道防幻觉题通过） |
   | **基础 RAG (`Top-2`)** | 14 / 20 | **70.0%** | 能定位出处，但跨页或复合问题易漏检（如第 2、14 题） |
   | **优化 RAG (`Top-6`)** | 16 / 20 | **80.0%** | 扩大召回窗口后显著提升，且防幻觉题 **100%** 拒答 |

   - **典型错例复盘与改进方向**：
     - **窄召回漏检**：`Top-2` 截断导致长论文结论页遗漏，调优切分（`1000/200`）与 `Top-6` 后直接修复。
     - **相似表征术语抢排**：例如问高分辨显微图像测得的晶格常数（`0.346 ± 0.020 nm`）时，XRD 晶格参数片段因关键词语义相近排入前排；后续可引入 **BM25 + 向量混合检索（Hybrid Search）**。
     - **长上下文局部/整体口径混淆与页码漂移**：如组件总面积与子电池面积混淆、跨片段引用页码错位；在前端通过 **原文片段折叠卡片** 辅助人工核验。

4. **Streamlit 交互式演示界面（Phase 3）**
   - 提供双标签页交互界面：支持侧边栏调节 `Top-K`、带出处的 RAG 实时问答、**参考文献原文折叠核验卡片**，以及结构化文献信息总表展示（使用 `@st.cache_data` 缓存本地索引）。

---

## 目录结构

```text
06_材料ai助手/
├── data/
│   ├── paper1.pdf ~ paper5.pdf   # 5 篇开源材料科学论文（仓库未附原文，复现时自行放入）
│   └── eval_20.json              # 20 道评测集（含 2 道防幻觉题）
├── output/
│   ├── papers_summary.csv        # 阶段一提取的材料-工艺-性能总表
│   ├── chunks.json               # 运行 step5 后本地生成的 616 个文本块
│   ├── embeddings.npy            # 运行 step6 后本地生成的向量矩阵
│   └── eval_results.csv          # 20 题三组对比评测明细
├── src/
│   ├── step1_read_pdf.py         # PDF 文本读取验证
│   ├── step2_test_api.py         # 大模型 API 连通测试
│   ├── step3_extract_json.py     # 单篇论文 JSON 结构化提取
│   ├── step4_batch_to_csv.py     # 批量文献提取与 Pandas 导出 CSV
│   ├── step5_chunk_pdfs.py       # 文献切块与页码出处标注
│   ├── step6_build_and_search.py # 向量库构建与余弦相似度检索
│   ├── step7_rag_qa.py           # 命令行 RAG 交互问答
│   ├── step9_eval_compare.py     # 20 题自动对比评测脚本
│   └── app.py                    # Streamlit 网页演示界面
├── .env.example                  # 密钥配置模板（复制为 .env 并填入自己的 API Key）
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 快速运行

### 1. 环境准备
```bash
conda create -n mat_ai python=3.11 -y
conda activate mat_ai
pip install -r requirements.txt
```

### 2. 配置密钥与准备文献
复制根目录的 `.env.example` 为 `.env`，填入硅基流动（Embedding）与阿里云百炼（对话/阅卷）密钥；如需从头完整复现建库，将待解析的材料论文 PDF（命名为 `paper1.pdf` ~ `paper5.pdf`）放入 `data/` 目录：
```env
SILICONFLOW_API_KEY=your_siliconflow_api_key
DASHSCOPE_API_KEY=your_dashscope_api_key
```

### 3. 运行流程
```bash
# 阶段一：批量提取论文结构化信息到 CSV
python src/step4_batch_to_csv.py

# 阶段二：切块、建向量库、跑 20 题对比评测
python src/step5_chunk_pdfs.py
python src/step6_build_and_search.py
python src/step9_eval_compare.py

# 阶段三：启动 Streamlit 网页界面
python -m streamlit run src/app.py
```

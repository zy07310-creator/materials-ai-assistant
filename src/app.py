import json
import os
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# 1 网页标题与宽屏布局 
st.set_page_config(page_title="材料文献助手",layout="wide")
st.title("材料文献信息提取 & RAG问答助手")

# 2 初始化客户端（硅基流动做向量检索+阿里云百炼做问答）
load_dotenv()
embed_client=OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
    timeout=30.0,
)

chat_client=OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 3 加载本地数据@ st.cahe_data 用来缓存结果，避免每次点按钮都重复读硬盘
@st.cache_data
def load_assests():
    with open("output/chunks.json","r",encoding="utf-8") as f:
        chunks = json.load(f)
    emb_matrix = np.load("output/embeddings.npy")
    summary_df = pd.read_csv("output/papers_summary.csv")
    return chunks,emb_matrix,summary_df
chunks,emb_matrix,summary_df = load_assests()

# 4 左侧边栏，可拖动调节top-k 召回数量
top_k = st.sidebar.slider("检索片段数量（Top-K）",min_value=2,max_value=8,value=6)
st.sidebar.info(f"当前知识库：5篇材料论文，共{len(chunks)}个文本块")

# 5 两个功能标签页
tab1,tab2 = st.tabs(["RAG 文献回答","文献信息总表"])

with tab1:
    question = st.text_input(
        "请输入你的材料科学问题：",
        placeholder="例如：LAGP 固态电解质最优SPA烧结温度和晶向间距是什么？",
    )
    if st.button("开始检索并回答") and question.strip():
        with st.spinner("正在检索论文并生成回答..."):
            q_vec = np.array(
                embed_client.embeddings.create(model="BAAI/bge-m3",input=
[question]).data[0].embedding,
                dtype=np.float32,
            )
            scores = (emb_matrix@q_vec)/(
                np.linalg.norm(emb_matrix,axis=1)*np.linalg.norm(q_vec)
            )
            top_indices = np.argsort(scores)[::-1][:top_k]
            hits=[(chunks[i],float(scores[i]))for i in top_indices]

            context = "\n\n".join(
                f"[出处：{c['source']}第{c['page']}页]\n{c['text']}" for c,_ in hits
            )
            prompt = f"请严格依据一下【文献片段】回答问题并标明出处，若无答案请回复“文献片段中未提及”。\n【文献片段】\n{context}\n【问题】{question}"
            resp = chat_client.chat.completions.create(
                 model="qwen-max",
                 temperature=0.1,
                 messages=[{"role":"user","content":prompt}],
            )
        st.subheader("AI 回答")
        st.write(resp.choices[0].message.content)

        st.subheader("参考文献出处（点击展开核验）")
        for rank,(c,score) in enumerate(hits,start=1):
            with st.expander(f"[{rank}]{c['source']}第{c['page']}页（相似度{score:.3f}）"):
                  st.write(c["text"])
with tab2:
      st.subheader("5 篇材料论文结构化提取结果")
      st.dataframe(summary_df,width="stretch")


    

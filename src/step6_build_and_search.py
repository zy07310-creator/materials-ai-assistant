import json
import os 
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# 1. 连接硅基流动站（同一个client，既能聊天也能做向量化）
load_dotenv()
client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
)
EMBED_MODEL="BAAI/bge-m3"  # 支持中英文跨语言检索的向量模型 为什么这个不放到client里面

# 2 读取上一步切好的109个文本块 
with open ("output/chunks.json","r",encoding="utf-8") as f:
    chunks=json.load(f)

# 3 分批把文本块转换成向量（每批20条，避免单词请求量太大）
vectors = []
batch_size=20
for i in range(0,len(chunks),batch_size):
    batch_texts=[c["text"] for c in chunks[i:i+batch_size]]
    resp = client.embeddings.create(model=EMBED_MODEL,input=batch_texts)
    for item in resp.data:
        vectors.append(item.embedding)
    print(f"已向量化：{min(i+batch_size,len(chunks))}/{len(chunks)}")

# 转换成NumPy矩阵保存到本地，以后直接加载不用重复算
emb_matrix = np.array(vectors,dtype=np.float32)
np.save("output/embeddings.npy",emb_matrix)
print("向量库已保存！矩阵形状",emb_matrix.shape)

# 5 测试检索：用中文提问，去英文论文找最相关的3段原文
question = "LAGP固态电解质的最优烧结温度和离子电导率是多少"
q_vec = np.array(
    client.embeddings.create(model=EMBED_MODEL,input=[question]).data[0].embedding,
)

# 计算余弦相似度：向量点积/（各自长度乘积）
scores = (emb_matrix@q_vec)/(
    np.linalg.norm(emb_matrix,axis=1)*np.linalg.norm(q_vec)
)

# 找出分数最高的3个下标（argsort从小到大排，[::1]反转成从大到小）
top_indices=np.argsort(scores)[::-1][:3]
print(f"\n 问题：{question}\n --- 检索到Top 3 原文 ---")
for rank , idx in enumerate(top_indices,start=1):
    c = chunks[idx]
    print(f"\n[{rank}]出处：{c['source']}第{c['page']}页 | 相似度:{scores[idx]:.3f}")
    print(c["text"][:200],"...")
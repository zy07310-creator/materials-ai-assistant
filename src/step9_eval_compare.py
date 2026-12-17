import json
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# 1 初始化客户端 & 加载向量库和20道测试题
load_dotenv()
embed_client = OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
    timeout=30.0,
    max_retries=2,
)
chat_client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    timeout=30.0,
    max_retries=2,
)
EMBED_MODEL = "BAAI/bge-m3"
CHAT_MODEL = "qwen-max"

with open ("output/chunks.json","r",encoding="utf-8") as f:
    chunks = json.load(f)
emb_matrix = np.load("output/embeddings.npy")

with open("data/eval_20.json","r",encoding="utf-8") as f:
    eval_data=json.load(f)
# 2 检索函数（支持传不同 top_k 做对比）
def retrieve(question,top_k=5):
    q_vec = np.array(
        embed_client.embeddings.create(model=EMBED_MODEL, input=[question]).data[0].embedding,
        dtype=np.float32,
    )
    scores = (emb_matrix @ q_vec) / (
        np.linalg.norm(emb_matrix,axis=1)*np.linalg.norm(q_vec)
    )
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]

# 3 两种作答方式：直接问大模型vsRAG回答

def ask_direct(question):
    resp = chat_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[{"role": "user", "content": f"请简明回答这个材料科学问题：{question}"}],
    )
    return resp.choices[0].message.content
def ask_rag(question,top_k=5):
    hits=retrieve(question,top_k=top_k)
    context = "\n\n".join(
        f"[出处：{c['source']} 第{c['page']}页]\n{c['text']}" for c in hits
    )
    prompt = f"""请严格依据以下【文献片段】简明回答问题并标明出处；若片段中无答案，直接回复“文献片段中未提及”。
【文献片段】
{context}
【问题】{question}"""
    resp = chat_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.1,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content

# 4 自动阅卷函数（LLM-asJudge）:对照标准答案打1分或0分
def judge(question,gold_answer,pred_answer,unanswerable):
    rule=(
        "这是一道防幻觉题：考生明确文献未提及/没有数据的1分，否则瞎编的0分。"
        if unanswerable
        else "只要考试答对了标准答案中的核心数值或核心结论即得1分，答错、编造或答“未提及”得0分"
    )
    prompt = f"""你是严格的材料学阅卷老师。{rule}
请严格输出JSON: {{"score": 0或1, "reason": "一句话简短理由"}}
【问题】{question}
【标准答案】{gold_answer}
【考生回答】{pred_answer}"""
    resp = chat_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    res = json.loads(resp.choices[0].message.content)
    return int(res.get("score",0)),res.get("reason","")

# 5 批量跑完20题 ，对比3种模式
rows = []
for item in eval_data:
    q = item["question"]
    gold = item["answer"]
    unans = item["unanswerable"]

    try:
        ans_direct = ask_direct(q)
        ans_rag2 = ask_rag(q, top_k=2)
        ans_rag6 = ask_rag(q, top_k=6)

        s_direct, _ = judge(q, gold, ans_direct, unans)
        s_rag2, _ = judge(q, gold, ans_rag2, unans)
        s_rag6, r_rag6 = judge(q, gold, ans_rag6, unans)

        rows.append({
            "题号": item["id"],
            "问题": q,
            "标准答案": gold,
            "直接问_回答": ans_direct,
            "直接问_得分": s_direct,
            "RAG_Top2_回答": ans_rag2,
            "RAG_Top2_得分": s_rag2,
            "RAG_Top6_回答": ans_rag6,
            "RAG_Top6_得分": s_rag6,
            "RAG_Top6_评语": r_rag6,
        })

        print(f"第{item['id']:2d}/20 题完成 | 直接问：{s_direct} | RAG(K=2):{s_rag2} | RAG(K=6):{s_rag6}")
    except Exception as e:
        print(f"第{item['id']:2d}/20 题出错，已跳过：{e}")
# 6 汇总准确率并保存csv
df = pd.DataFrame(rows)
df.to_csv("output/eval_results.csv",index=False,encoding="utf-8-sig")
print("\n=== 20 题评测准确率对比 ===")
print(f"1. 直接问大模型准确率：{df['直接问_得分'].mean()*100:.1f}% ({df['直接问_得分'].sum()}/20)")
print(f"2. 基础 RAG (Top-2) ：{df['RAG_Top2_得分'].mean()*100:.1f}% ({df['RAG_Top2_得分'].sum()}/20)")
print(f"3. 优化 RAG (Top-6) ：{df['RAG_Top6_得分'].mean()*100:.1f}% ({df['RAG_Top6_得分'].sum()}/20)")



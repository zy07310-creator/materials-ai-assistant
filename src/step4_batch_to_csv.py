import json
import os
import pandas as pd
import pymupdf
from dotenv import load_dotenv
from openai import OpenAI

# 1.读取密钥连接大模型
load_dotenv()
client=OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
)

# 2. 定义函数：专门用于提取“单篇”论文信息
def extract_one_paper(pdf_path):
    doc = pymupdf.open(pdf_path)
    text = ""
    for i in range(min(50,len(doc))):
        text += doc[i].get_text()
    doc.close()
    prompt = f""""
请从下面这篇材料论文文本中提取信息，严格以JSON格式输出，不要多余解释。
未提及请填“未提及”，必须包含以下三个键：
-“材料名称”
-“工艺参数”
-“关键性能”
注意：每个键对应的值必须是一段简洁的中文纯文本（字符串），不要嵌套字典或列表，关键性能尽量包含具体数值和单位。
论文文本：
{text[:15000]}
"""
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",
        temperature=0.1,
        response_format={"type":"json_object"},
        messages=[{"role":"user","content":prompt}]
    )
    return  json.loads(response.choices[0].message.content)
# 3 批量处理data文件夹里的所有PDF
data_dir = "data"
results = []
for filename in sorted(os.listdir(data_dir)):
    if not filename.endswith(".pdf"):
        continue 

    pdf_path = os.path.join(data_dir,filename)
    print(f"正在处理：{filename}...")

    try:
        info = extract_one_paper(pdf_path)
        results.append({
            "文件名":filename,
            "材料名称":info.get("材料名称","未提及"),
            "工艺参数":info.get("工艺参数","未提及"),
            "关键性能":info.get("关键性能","未提及"),
            "状态":"成功",
        })
    except Exception as e:
        # 万一这篇出错，记录报错但不中断程序，继续跑下一篇
        print(f" [出错]{filename}:{e}")
        results.append({
            "文件名":filename,
            "材料名称":"",
            "工艺参数":"",
            "关键性能":"",
            "状态":"失败",
        })
        # 用pandas转换成表格并保存记录CSV
    df = pd.DataFrame(results)
    output_path="output/papers_summary.csv"
    df.to_csv(output_path,index=False,encoding="utf-8-sig")

    print("\n 全部处理完成！表格预览：")
    print(df)
    print(f"\n已保存到:{output_path}")


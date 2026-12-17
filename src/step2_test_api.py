import os
import pymupdf
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()
api_key = os.getenv("SILICONFLOW_API_KEY")
client=OpenAI(
    api_key=api_key,
    base_url="https://api.siliconflow.cn/v1",
)
doc = pymupdf.open("data/paper1.pdf")
text=doc[0].get_text()[:1500]
doc.close()
response=client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {"role":"user","content":f"请用中文一句话总结这篇材料论文研究了什么:\n\n{text}"}
    ],
)
print(response.choices[0].message.content)
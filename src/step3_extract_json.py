import json         # 处理数据 把 “name”：“张三”，“score”：95，这种整齐的键值对
import os           # 找文件读路径 检查文件存不存在
import pymupdf      # 从PDF提取文字
from dotenv import load_dotenv # openai密钥我不能写到代码里面 我建立一个文件
from openai import OpenAI # 从openai里面调用OpenAI大模型
# 1读取密钥连接大模型 
load_dotenv()      
client=OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
)
# 2 用for循环读取论文前三页 
doc = pymupdf.open("data/paper1.pdf")
text=""
for i in range (min(3,len(doc))):
    text += doc[i].get_text()
doc.close()
text=text[:5000]
# 3 写提示词 ：明确规定要提取哪三个字段
prompt=f"""
请从下面这篇材料论文文本中提取信息，严格以JSON格式输出，不要输出多余解释。
如果论文中未明确提及某项，请填“未提及”
必须包含一下三个键：
-"材料名称"
-"工艺参数"
-"关键性能"
论文文本：
{text}
"""
# 4 调用大模型 （低温度 + 强制 JSON 模式，防止乱发挥）
response=client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    temperature=0.1,
    response_format={"type":"json_object"},
    messages=[{"role":"user","content":prompt}],
)
# 5 把大模型返回的JSON字符串 ，解析成Python字典。
raw_reply=response.choices[0].message.content
data=json.loads(raw_reply)
print("解释后的类型：",type(data))
print("材料名称：",data["材料名称"])
print("工艺参数：",data["工艺参数"])
print("关键性能:",data["关键性能"])
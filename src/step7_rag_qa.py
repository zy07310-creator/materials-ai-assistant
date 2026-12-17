import json                               # 导入整个库，会用到库里面的很多东西
import os
import numpy as np                        # 导入整个库，库名太长了简写一下
from dotenv import load_dotenv            # 导入库里的某个函数来用，直接拿出来用更方便。不然需要加入前缀。咱们需要调用大模型要扣账户里面的钱，所以咱们把密钥写在.env文件里面，发给你别人只发代码不发密钥。
from openai import OpenAI                 # client = openai.OpenAI()
                                          # 第一个open装在电脑Python里面的openai工具箱（有各种水龙头，普通水龙头豆包，高速水龙头DeepSeek），就是把远端的大模型写到我们程序里面的能力，这些还只在箱子里躺着还没有安装到墙上。
                                          # from openai import OpenAI 从工具箱把水龙头拿出来 
                                          # client = OpenAI（）这个把水龙头安装到墙上，插上水卡（key）
                                          # dotenv 不给别人看自己的密钥时候使用
                                          # load_dotenv()就是把水卡密码从私人纸条里面读出来（.env），放到家里面的环境变量里面，
                                          # 动手装一个水龙头起名client，OpenAI（）立刻动手执行装水龙头，（）里面写的东西就是安装时给他配置的参数水卡水厂参数，
                                          # os.getenv（）找出SILICONGLOW_API_KEY找出密钥，因为你加载的.env里面可能有很多东西 不然OpenAI会默认找OpenAI的报错
                                          # URL 是网址水厂
                                          # OpenAI（）我只需要连上这个这个店，先把等会要点的菜记下来，用谁叫谁干活，如果我把它写到里面，那就默认，我进入

# 1 连接硅基流动+ 加载上一次存好的的文本块和向量库
load_dotenv()
client=OpenAI(
    api_key=os.getenv("SILICONFLOW_API_KEY"),
    base_url="https://api.siliconflow.cn/v1",
)
EMBED_MODEL = "BAAI/bge-m3"                 # 向量模型，专门负责把文字变成一串电脑能看懂的数字（向量），用来帮程序在你文档里快速找出最相关的段落
CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"     # 对话模型，专门写问答，专门负责看懂搜出来的资料和你的问题，用人话组织出最终答案

with open ("output/chunks.json","r",encoding="utf-8") as f:  # with 用完帮我们主动关门的管家 ，先借用资源到干活到用完必须关闭，结束缩进自动帮我关闭，用处连数据库，跑ai模型算梯度
                                                             #/代表打开文件output里面的chunks.json
                                                             # 编码：就是把汉字翻译成0101 现在通用标准字典叫UTF-8
                                                             # 你现在JSON里面还都是字符串，就是文本。现在使用json.load(f),就会把字符串读出来自动翻译成Python列表/字典，装进chunks
    chunks = json.load(f)                                    # load 表示加载 load_dotenv() 文件里面密钥加载进来 
                                                             # json.load(f)用JSON工具箱，文件里面的文字段落加载进来
emb_matrix = np.load("output/embeddings.npy")                # NumPy用NumPy工具箱，把output文件夹里面的Embedding.ny数字大表加载进程序，叫emb_matrix.自带打开文件，读取，关门，一条龙服务。
                                                              # 我的资料切成了100段，每段翻译成1024个小数，100行*1024列的数字
                                                              # emb_matrix 给我加载出来的超大数字表格起个名字，emb=embedding向量，matrix矩阵  bge-m3 他会把任何一段文字，从1024个不同角度打分，怎么退货[0.92(售后有关)，-0.15（和做菜无关），]共（1024个数）
# 2 检索函数：根据问题找出最相关的Top k段原文 
def retrieve(question,top_k=3):                             # def 定义一个函数 retrieve 就是检索，干活前要交给函数“原料”参数（），question 就是问题，top_k=3挑前几名最相关的的段落
    q_vec = np.array(
        client.embeddings.create(model=EMBED_MODEL,input=[question]).data[0].embedding,
        dtype=np.float32,
    )      # q_问题（question），vecTor（向量）问题的向量。 调用数学工具箱NumPy里的array，就是把普通数字转换成Excel等格式方便计算
           # 用水龙头client 里面的向量功能（embedding）create才是正在拧开开关（）第一个参数告诉平台用哪个模型干活，第二个参数，把你的问题放进列表里面交给模型去翻译，平台干完活会记回应各种杂项的大快递盒子，.data就是打开大盒子，从结果列表里面打开第一条，【0】就是第一个问题第一列，.embedding就是把第一条结果拆成一层，最终拆成1024个小数，再把这个小数转进高速计算的表格，
           # 每个小数只占32格 大概到七位数字 ，
    scores = (emb_matrix @ q_vec) /(
        np.linalg.norm(emb_matrix,axis=1)* np.linalg.norm(q_vec)
    )
    # scores是分数 把最后一排算出来的相似度存进这个变量里面资料有100段就有100个分数 
    # 之前加载进来的资料库数字大表100行，每行1024列个数字 @ NumPy里面逐项相乘再求和。他会把我的问题体检表和资料库里面100段体检表的1024个数分别逐项相乘再相加 算出100个原始重合分
    # /除号 NumPy数学工具箱。里面的.linalg 线性代数缩写 专门做几何代数 缩写。
    # .norm 算这排数字的总大小总长度。第一个（）emb_matrix，axis，要算出这100段，各自总大小，要把这个总大小，分别乘我问题的总大小，
    top_indices = np.argsort(scores)[::-1][:top_k]
    # top排在前面的 indices是编号 调用数学工具箱NumPy里面的.argsort() 按分数从低到高排队，他给的不是分数而是编号[0.2,0.95,0.5,0.8][0,2,3,1]  [:::-1]就是把分数从高编到低 [1,3,2,0][:top_k]只截取最前面top_k个
    return [chunks[i] for i in top_indices]    
# 输出的是一个字典{"source":"操作手册.pdf"，"page":12,"text":"退货申请在7天内申请"}               # return的话就是干完活就把结果递出来 然后donc=retrieve()就能把结果赋给这个变量
                                                              # 返回一个新列表原文 拿着前三名领奖单一个一个念出来

# 3 问答函数：把搜索到的原文 塞给大模型，按要求严格依据原文并附带出处
def rag_answer(question,top_k=3):
    hits=retrieve(question,top_k=top_k)

    # 把3段参考原文并成一段带出处的字符串
    context_parts = []
    for c in hits:
        context_parts.append(f"[出处：{c['source']}第{c['page']}\n{c['text']}")  # 紫色的{}就是f 填空槽用来的变量 c是一个字典 取字典的值 这里的第一个[]就是装饰作用
    context = "\n\n".join(context_parts)        # “”按两下回车 join就是首尾粘在一起 排成整齐文字。
    prompt = f"""
你现在是一名严谨的的材料学科研助手。请严格根据下面提供的的【文献片段】回答用户问题。
规则：
1.只能使用文献片段中的信息，禁止编造；若片段中没有答案，请直接回答“检索到文献片段中未提及”
2. 回答中的关键数据或结论后，必须标明出处（例如：[paper2.pdf 第5页]）
【文献片段】
{context}
【用户问题】
{question}
"""
    resp = client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.1,
            messages=[{"role":"user","content":prompt}],
    )
    # response的缩写 resp client客户端 的聊天功能区  chat.completions聊天生成回答功能，create让大模型开始干活 
    return resp.choices[0].message.content
# 4 终端互动问答循环（输入q退出）
print("材料文献RAG助手已就绪！（输入q退出）")
while True:
    q = input ("\n请输入你的问题：").strip()
    if q.lower() == "q":
        break
    if not q:
        continue
    print("\nAI 回答：")
    print(rag_answer(q,top_k=5))
import json
import os
import pymupdf

def split_text(text,chunk_size=500,overlap=100):
    """" 把一段长文本按固定字数切块，相邻块保留一点重"""
    chunks = []
    start = 0
    while start <len(text):
        end=start+chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size-overlap
    return chunks
    
data_dir = "data"
all_chunks = []

for filename in sorted(os.listdir(data_dir)):
    if not filename.endswith(".pdf"):
        continue
    doc = pymupdf.open(os.path.join(data_dir,filename))
    # enumerate(...start=1)帮我们顺便数出当前是第几页
    for page_num ,page in enumerate(doc,start=1):
        page_text = page.get_text().strip()
        for piece in split_text(page_text,chunk_size=500,overlap=100):
            all_chunks.append({
                "source":filename, 
                "page":page_num,
                "text":piece,
            })
    doc.close()
# 保存JSON文件，供下一步向量化使用

output_path ="output/chunks.json"
with open(output_path,"w",encoding="utf-8") as f:
    json.dump(all_chunks,f,ensure_ascii=False,indent=2)
print(f"切分完成！5篇论文共切出{len(all_chunks)}个文本块。")
print("第1块预览：",all_chunks[0])

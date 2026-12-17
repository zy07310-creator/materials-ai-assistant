import pymupdf
pdf_path="data/paper1.pdf"
doc = pymupdf.open(pdf_path)
print("这篇论文总页数：",len(doc))
first_page=doc[0].get_text()
doc.close()
print("---前五百字内容---")
print(first_page[:500])

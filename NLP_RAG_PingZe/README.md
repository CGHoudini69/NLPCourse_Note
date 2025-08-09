# NLP RAG 平仄專案

## 專案介紹
本專案目的是從廣韻小學堂 HTML 檔案中提取漢字的平仄屬性，整理成 JSON 格式，並提供平仄分類功能。

## 資料結構

```
NLP_RAG_PingZe/
├── data/
│   ├── html/           # 原始 HTML 檔案 (ping_html.txt, shang_html.txt, qu_html.txt, ru_html.txt)
│   ├── word_list/      # 從 HTML 提取的字元列表 (ping_list.txt, shang_list.txt, qu_list.txt, ru_list.txt)
│   └── pingze.json     # 平仄對照 JSON 檔案
├── src/
│   ├── extracting.py   # 從 data/html 提取字元到 data/word_list
│   └── classifying.py  # 讀取 data/word_list，輸出平仄 JSON
├── docs/
│   ├── images/         # 範例圖檔
│   └── *.pdf/.rtf      # 項目相關文件
├── requirements.txt    # Python 相依套件列表
└── README.md           # 專案說明
```

## 使用方法

1. 安裝 Python 相依套件

   ```powershell
   pip install -r requirements.txt
   ```

2. 提取 HTML 中的字元

   ```powershell
   cd src
   python extracting.py
   ```

   - `extracting.py` 會從 `data/html` 讀取 HTML 檔案，將所有 Unicode 字元（排除空白）寫入 `data/word_list`。

3. 生成平仄 JSON

   ```powershell
   python classifying.py
   ```

   - `classifying.py` 匯入 `data/word_list` 中的列表，將平聲與仄聲合併並存成 `data/pingze.json`。  

## 開發流程

- 從廣韻小學堂網頁下載 HTML 原始檔，放置到 `data/html` 資料夾。
- 執行 `extracting.py` 生成字元列表。
- 執行 `classifying.py` 生成最終平仄 JSON 檔。

---

*此專案結構與說明適合直接上傳至 GitHub，方便後續維護與分享。*

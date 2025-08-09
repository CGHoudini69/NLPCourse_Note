from bs4 import BeautifulSoup
import os

# 從 HTML 提取 Unicode 字符到文本文件

def extract_unicode_characters(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as file:
        html = file.read()
    soup = BeautifulSoup(html, 'html.parser')
    unicode_chars = soup.find_all('td', class_='UnicodeChar')
    characters = []
    image_count = 0
    for td in unicode_chars:
        text = td.get_text(strip=True)
        if text:
            characters.append(text)
        else:
            if td.find('img'):
                image_count += 1
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for char in characters:
            f.write(char + '\n')
    print(f"{input_path} 提取完成，共 {len(characters)+image_count} 項，包括 {len(characters)} 個字元，{image_count} 張圖片，輸出至 {output_path}")

if __name__ == '__main__':
    # 假定 HTML 文件位於 data/html
    html_dir = os.path.join(os.path.dirname(__file__), '../data/html')
    word_list_dir = os.path.join(os.path.dirname(__file__), '../data/word_list')
    for fname in ['ping_html.txt', 'shang_html.txt', 'qu_html.txt', 'ru_html.txt']:
        input_path = os.path.join(html_dir, fname)
        output_path = os.path.join(word_list_dir, fname.replace('_html.txt', '_list.txt'))
        extract_unicode_characters(input_path, output_path)

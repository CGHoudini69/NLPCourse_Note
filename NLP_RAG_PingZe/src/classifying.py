import json
import os

def load_chars(filepath):
    """
    Load characters from a text file, filtering out whitespace.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return set(c for c in f.read() if c.strip())


def main():
    # Determine directories
    base_dir = os.path.dirname(__file__)
    word_list_dir = os.path.normpath(os.path.join(base_dir, '../data/word_list'))
    output_path = os.path.normpath(os.path.join(base_dir, '../data/pingze.json'))

    # Load ping characters
    ping_file = os.path.join(word_list_dir, 'ping_list.txt')
    ping_set = load_chars(ping_file)

    # Load ze characters (shang, qu, ru)
    ze_set = set()
    for name in ['shang_list.txt', 'qu_list.txt', 'ru_list.txt']:
        file_path = os.path.join(word_list_dir, name)
        ze_set |= load_chars(file_path)

    # Save to JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({'平': sorted(ping_set), '仄': sorted(ze_set)}, f, ensure_ascii=False)

    print(f"平仄 JSON 已生成，共收錄 {len(ping_set.union(ze_set))} 個字元。 文件路徑: {output_path}")


if __name__ == '__main__':
    main()

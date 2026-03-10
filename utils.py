import json
import os
from typing import Dict, List, Any, Optional, Set, Tuple

def load_jsonl(filepath):
    """加载JSONL文件"""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def save_jsonl(data: List[Dict], filepath: str):
    """保存为JSONL格式"""
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def load_json(filepath):
    """加载JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

# 把一整行的jsonl转化为json方便查看
def jsonl_2_json(jsonl_path):
     data = load_jsonl(jsonl_path)
     with open(jsonl_path.replace(".jsonl", "_2_json.json"), "w", encoding="utf-8") as f:
         json.dump(data, f, ensure_ascii=False, indent=2)

# 获取路径下的所有json文件
def get_json_files(path):
    json_files = []
    for file in os.listdir(path):
        if file.endswith(".json"):
            json_files.append(os.path.join(path, file))
    return json_files
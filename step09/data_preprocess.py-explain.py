#!/usr/bin/env python3
"""
Step 09：数据预处理管道（教学注释版）
======================================
完整的文本数据预处理流程：
1. 清洗（去除多余空白、HTML 标签、特殊字符）
2. 分句/分段
3. 标准化（大小写、Unicode 规范化）
4. 过滤（长度过滤、语言过滤）
5. 序列化（保存为 JSONL 格式）

用法：
    python step09/data_preprocess.py [--input data/corpus.txt] [--output data/cleaned.jsonl]
"""
import re
import json
import unicodedata
from pathlib import Path


class TextPreprocessor:
    """文本预处理管道。"""

    def __init__(self, min_length=10, max_length=500):
        self.min_length = min_length
        self.max_length = max_length

    def clean(self, text):
        '''
        1. 文本清洗
           原始文本数据通常包含各种噪声，需要清洗：
           
           - Unicode 规范化（NFKC）：
             将全角字符转为半角，兼容字符转为标准形式
             例如："ＡＢＣ" -> "ABC"，"ﬁ" -> "fi"
           
           - 去除多余空白：
             将连续空格、制表符、换行符合并为单个空格
           
           - 去除 HTML 标签：
             从网页抓取的文本通常包含 <div>、<p> 等标签
           
           - 去除 URL：
             链接通常不包含语义信息，且长度不定
        '''
        text = unicodedata.normalize('NFKC', text)
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'http\S+|www\.\S+', '', text)
        return text

    def normalize(self, text):
        '''
        2. 文本标准化
           - 统一大小写（可选，取决于任务）
           - 去除首尾标点
           
           注意：对于某些任务（如命名实体识别），
           大小写是有意义的，不应该统一。
        '''
        text = text.strip('.!,;:?')
        return text

    def filter_by_length(self, text):
        '''
        3. 长度过滤
           过短的句子可能没有意义（如标点符号），
           过长的句子可能导致训练不稳定。
           
           典型值：
           - min_length=10：至少 10 个字符
           - max_length=500：最多 500 个字符（约 100 个英文单词）
        '''
        return self.min_length <= len(text) <= self.max_length

    def process_line(self, line):
        """处理单行文本。"""
        text = self.clean(line)
        text = self.normalize(text)
        if self.filter_by_length(text):
            return text
        return None

    def process_file(self, input_path, output_path):
        '''
        4. 完整处理管道
           1. 读取文件
           2. 逐行处理：clean -> normalize -> filter
           3. 保存为 JSONL 格式
           
           为什么用 JSONL？
           - 每行一个 JSON 对象，易于流式处理
           - 可以并行读写
           - 兼容大多数 NLP 工具（HuggingFace Datasets 等）
           - 结构化存储，可以添加额外元数据
        '''
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        stats = {'total': 0, 'kept': 0, 'filtered': 0, 'cleaned': []}

        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                stats['total'] += 1
                result = self.process_line(line)
                if result:
                    stats['kept'] += 1
                    stats['cleaned'].append(result)
                else:
                    stats['filtered'] += 1

        with open(output_path, 'w', encoding='utf-8') as f:
            for text in stats['cleaned']:
                f.write(json.dumps({'text': text}, ensure_ascii=False) + '\n')

        print(f"处理完成:")
        print(f"  总行数: {stats['total']}")
        print(f"  保留: {stats['kept']} ({stats['kept']/stats['total']*100:.1f}%)")
        print(f"  过滤: {stats['filtered']}")
        print(f"  输出: {output_path}")
        return stats


def main():
    import argparse
    parser = argparse.ArgumentParser(description="数据预处理管道")
    parser.add_argument("--input", type=str, default="data/some_real_text.txt", help="输入文件")
    parser.add_argument("--output", type=str, default="data/cleaned.jsonl", help="输出文件")
    parser.add_argument("--min-length", type=int, default=10, help="最小长度")
    parser.add_argument("--max-length", type=int, default=500, help="最大长度")
    args = parser.parse_args()

    preprocessor = TextPreprocessor(min_length=args.min_length, max_length=args.max_length)
    stats = preprocessor.process_file(args.input, args.output)

    if stats['cleaned']:
        print("\n预处理样例:")
        for text in stats['cleaned'][:3]:
            print(f"  {text[:60]}...")


if __name__ == "__main__":
    main()

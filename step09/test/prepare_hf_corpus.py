# prepare_hf_corpus.py
# 需要先 pip install datasets

from datasets import load_dataset
import os

# 选择一个容易出现重复的开源数据集（中文/英文都可）
# 选项推荐（任选其一）：
# 1. oscar - 原始网页数据，重复较多
# 2. fineweb-edu - 教育类筛选过的数据，相对干净但仍有重复
# 3. wikipedia - 比较干净，但可以人为制造重复来测试

dataset_name = "oscar"          # 或 "fineweb-edu", "wikipedia"
subset = "unshuffled_deduplicated_zh"  # 中文示例；英文可用 "unshuffled_deduplicated_en"

print(f"正在下载数据集：{dataset_name} ({subset}) ...")

ds = load_dataset(
    dataset_name,
    subset,
    split="train",
    streaming=True,          # 流式加载，不吃爆内存
    trust_remote_code=True
)

output_dir = "hf_corpus_raw"
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(output_dir, "raw_text_10M_lines.txt")

print(f"开始写入前 10M 行文本到：{output_file}")

count = 0
MAX_LINES = 10_000_000

with open(output_file, "w", encoding="utf-8") as f:
    for example in ds:
        text = example.get("text", "").strip()
        if text:
            f.write(text + "\n")
            count += 1
            if count % 100_000 == 0:
                print(f"已写入 {count:,} 行...")
            if count >= MAX_LINES:
                break

print(f"完成！共写入 {count:,} 行")
print(f"文件路径：{output_file}")
print("文件大小约：", os.path.getsize(output_file) / (1024**3), "GB")
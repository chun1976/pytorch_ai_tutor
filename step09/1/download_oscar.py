from datasets import load_dataset

ds = load_dataset(
    "oscar-corpus/OSCAR-2301",
    "zh",
    split="train"
)

# 小切片
ds_small = ds.shuffle(seed=42).select(range(200_000))
ds_small.save_to_disk("/data/datasets/oscar_zh_200k")

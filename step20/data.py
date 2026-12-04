#!/usr/bin/env python3
"""Step 20: MNIST + template captions for tiny CLIP / captioning.

The dataset is deliberately simple: 10 digit classes, three sentence templates
per class. The chapter is about the *pipeline* (contrastive alignment, shared
embedding space, image-conditioned decoding), not about open-vocabulary caption
quality — that limitation is stated in the README.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
STEP12 = HERE.parent / "step12"
MNIST_ROOT = HERE.parent / "step01" / "data"

TEMPLATES = (
    "a photo of the digit {d}",
    "the number {d}",
    "an image showing {d}",
)


def load_tokenizer(path: Path | None = None):
    path = path or STEP12 / "data" / "tokenizer.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run step12/prepare_corpus.py first")
    if "step12_tokenizer" not in sys.modules:
        spec = importlib.util.spec_from_file_location("step12_tokenizer", STEP12 / "tokenizer.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["step12_tokenizer"] = module
        spec.loader.exec_module(module)
    return sys.modules["step12_tokenizer"].BPETokenizer.load(path)


def caption_for(digit: int, template_index: int = 0) -> str:
    return TEMPLATES[template_index % len(TEMPLATES)].format(d=digit)


BOS_ID = 1
EOS_ID = 2


def encode_captions(captions: list[str], tokenizer, max_len: int = 32) -> torch.Tensor:
    """``[BOS] + caption + [EOS]``, right-padded with <pad> (id 0)."""
    ids = []
    for text in captions:
        seq = [BOS_ID] + tokenizer.encode(text)[:max_len - 2] + [EOS_ID]
        seq = seq + [0] * (max_len - len(seq))
        ids.append(seq)
    return torch.tensor(ids, dtype=torch.long)


def load_mnist(train: bool, max_samples: int | None = None):
    from torchvision import datasets, transforms

    dataset = datasets.MNIST(
        root=str(MNIST_ROOT), train=train, download=True,
        transform=transforms.ToTensor(),
    )
    count = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    images = torch.stack([dataset[i][0][0] for i in range(count)]).unsqueeze(1)
    labels = torch.tensor([dataset[i][1] for i in range(count)], dtype=torch.long)
    return images, labels


class CaptionDataset(Dataset):
    """One caption per image, cycling through the templates."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, tokenizer,
                 max_len: int = 32, template_offset: int = 0,
                 fixed_template: bool = False) -> None:
        self.images = images
        self.labels = labels
        # Captioning is ill-posed with three interchangeable templates (the image
        # does not determine which one), so the decoder is trained on a single
        # canonical template. CLIP still sees the varied templates.
        texts = [caption_for(int(label), 0 if fixed_template else index + template_offset)
                 for index, label in enumerate(labels)]
        self.tokens = encode_captions(texts, tokenizer, max_len)
        self.texts = texts

    def __len__(self) -> int:
        return self.images.size(0)

    def __getitem__(self, index: int):
        return self.images[index], self.tokens[index], self.labels[index]


def caption_bank(tokenizer, max_len: int = 32):
    """Every (digit, template) pair — the retrieval gallery."""
    texts = [caption_for(digit, t) for digit in range(10) for t in range(len(TEMPLATES))]
    tokens = encode_captions(texts, tokenizer, max_len)
    labels = torch.tensor([digit for digit in range(10) for _ in TEMPLATES])
    return tokens, labels, texts


def main() -> None:
    tokenizer = load_tokenizer()
    images, labels = load_mnist(train=False, max_samples=10)
    dataset = CaptionDataset(images, labels, tokenizer)
    print("images", images.shape, "labels", labels.tolist())
    for text, tokens in zip(dataset.texts[:3], dataset.tokens[:3]):
        print(f"{text!r} → {tokens.tolist()}")


if __name__ == "__main__":
    main()

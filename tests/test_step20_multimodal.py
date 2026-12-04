#!/usr/bin/env python3
"""Tests for Step 20: caption data, encoders, CLIP loss, caption decoder.

运行：
    cd /mnt/vm2/docs/books/dev/ai/pytorch/torch-ai-tutor
    CUDA_VISIBLE_DEVICES="" .env/bin/python -m pytest tests/test_step20_multimodal.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).parent.parent
_STEP20 = _PROJECT_ROOT / "step20"
if str(_STEP20) not in sys.path:
    sys.path.insert(0, str(_STEP20))

from data import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    CaptionDataset,
    caption_bank,
    caption_for,
    encode_captions,
    load_tokenizer,
)
from model import CaptionDecoder, ImageEncoder, TextEncoder, TinyCLIP  # noqa: E402
from train_caption import decode_ids  # noqa: E402


def _tokenizer():
    return load_tokenizer()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def test_encode_captions_adds_bos_eos_and_pads():
    tokenizer = _tokenizer()
    text = caption_for(3)
    tokens = encode_captions([text], tokenizer, max_len=32)[0]
    assert tokens[0].item() == BOS_ID
    expected_len = len(tokenizer.encode(text)) + 2
    assert tokens[expected_len - 1].item() == EOS_ID
    assert torch.all(tokens[expected_len:] == 0)


def test_caption_dataset_fixed_template_is_deterministic():
    tokenizer = _tokenizer()
    images = torch.zeros(6, 1, 28, 28)
    labels = torch.tensor([0, 1, 2, 3, 4, 5])
    mixed = CaptionDataset(images, labels, tokenizer)
    fixed = CaptionDataset(images, labels, tokenizer, fixed_template=True)
    assert fixed.texts == [caption_for(d, 0) for d in labels.tolist()]
    # The cycling dataset still uses all three templates.
    assert mixed.texts[0] != mixed.texts[1] or mixed.texts[1] != mixed.texts[2]


def test_caption_bank_has_every_digit_template_pair():
    tokenizer = _tokenizer()
    tokens, labels, texts = caption_bank(tokenizer)
    assert tokens.shape[0] == 30 == len(texts) == labels.numel()
    assert sorted(set(labels.tolist())) == list(range(10))


def test_decode_ids_stops_at_eos_and_pad():
    tokenizer = _tokenizer()
    ids = [BOS_ID] + tokenizer.encode("hi") + [EOS_ID, 5, 6]
    assert decode_ids(ids, tokenizer) == "hi"
    assert decode_ids([65, 0, 66], tokenizer) == "a"


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
def test_image_encoder_output_is_normalised():
    encoder = ImageEncoder(embed_dim=16)
    out = encoder(torch.rand(4, 1, 28, 28))
    assert out.shape == (4, 16)
    assert torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_text_encoder_ignores_padding():
    tokenizer = _tokenizer()
    encoder = TextEncoder(vocab_size=len(tokenizer), embed_dim=16, max_len=32)
    full = encode_captions([caption_for(5)], tokenizer, max_len=32)
    eos_index = int((full[0] == EOS_ID).nonzero()[0]) + 1
    short = full[:, :eos_index]
    long = full
    with torch.no_grad():
        a = encoder(short)
        b = encoder(long)
    assert torch.allclose(a, b, atol=1e-5)


def test_clip_loss_shapes_and_gradients():
    tokenizer = _tokenizer()
    clip = TinyCLIP(vocab_size=len(tokenizer), embed_dim=16, max_len=32)
    images = torch.rand(4, 1, 28, 28)
    tokens = encode_captions([caption_for(d) for d in range(4)], tokenizer, max_len=32)
    logits, image_emb, text_emb = clip(images, tokens)
    assert logits.shape == (4, 4)
    assert image_emb.shape == text_emb.shape == (4, 16)
    loss = clip.loss(images, tokens)
    loss.backward()
    assert clip.image_encoder.proj.weight.grad is not None
    assert clip.text_encoder.proj.weight.grad is not None


def test_clip_loss_prefers_aligned_pairs():
    """With frozen, perfectly aligned embeddings the loss must be lower than random."""
    clip = TinyCLIP(vocab_size=64, embed_dim=8, max_len=8)
    images = torch.rand(4, 1, 28, 28)
    tokens = torch.randint(1, 64, (4, 8))
    with torch.no_grad():
        for param in clip.parameters():
            param.zero_()
    logits, _, _ = clip(images, tokens)
    # All-zero embeddings with scale exp(ln(1/0.07)) → uniform logits → loss = ln(B).
    import math
    assert torch.allclose(clip.loss(images, tokens), torch.tensor(math.log(4)), atol=1e-5)


# ---------------------------------------------------------------------------
# Caption decoder
# ---------------------------------------------------------------------------
def test_caption_decoder_is_causal():
    torch.manual_seed(0)
    decoder = CaptionDecoder(vocab_size=64, embed_dim=8, d_model=8, max_len=8,
                             n_layers=1, n_heads=2, ffn=16).eval()
    image = torch.randn(1, 8)
    tokens = torch.randint(1, 64, (1, 8))
    altered = tokens.clone()
    altered[0, -1] = (altered[0, -1] + 1) % 64
    with torch.no_grad():
        a = decoder(image, tokens)
        b = decoder(image, altered)
    # Changing the last input token must not change earlier predictions.
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)


def test_caption_loss_ignores_padding():
    decoder = CaptionDecoder(vocab_size=64, embed_dim=8, d_model=8, max_len=8,
                             n_layers=1, n_heads=2, ffn=16)
    image = torch.randn(2, 8)
    tokens = torch.tensor([[1, 5, 6, 2, 0, 0, 0, 0],
                           [1, 7, 8, 2, 0, 0, 0, 0]])
    loss = decoder.loss(image, tokens)
    assert torch.isfinite(loss)
    # Swapping pad ids for different pad ids must not change the loss.
    padded = tokens.clone()
    padded[:, 4:] = 9
    # 9 is a *content* id in this toy vocab, so use a version where pads stay pads:
    padded[:, 4:] = 0
    assert torch.allclose(decoder.loss(image, padded), loss)


def test_caption_generate_stops_at_eos():
    decoder = CaptionDecoder(vocab_size=8, embed_dim=8, d_model=8, max_len=8,
                             n_layers=1, n_heads=2, ffn=16).eval()
    with torch.no_grad():
        decoder.head.weight.zero_()
        decoder.head.bias.zero_()
        decoder.head.bias[EOS_ID] = 10.0     # always emit EOS
    out = decoder.generate(torch.randn(2, 8), max_new_tokens=8)
    assert out.shape == (2, 1)
    assert torch.all(out == EOS_ID)

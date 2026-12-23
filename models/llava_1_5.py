"""Local Hugging Face LLaVA-1.5-7B. No download, GPU selection or remote code."""

from pathlib import Path


def read_image(path):
    import torch
    import numpy as np
    from torchvision.io import decode_image
    from PIL import Image

    try:
        return decode_image(str(path), mode="RGB")
    except RuntimeError:
        with Image.open(path) as im:
            return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)


def load_model(model_path, device, backend="sdpa"):
    import torch
    from transformers import LlavaForConditionalGeneration, LlavaProcessor

    if not Path(model_path).is_dir():
        raise FileNotFoundError("Use --model-path pointing to local llava-hf/llava-1.5-7b-hf")
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "LLaVA replay requires CUDA. Use --mode scores for CPU-only verification."
        )
    # In Transformers 4.57.1 the archived pair is slow CLIP + fast Llama.
    # Passing use_fast=False would also replace the tokenizer.
    proc = LlavaProcessor.from_pretrained(model_path, local_files_only=True)
    if not proc.tokenizer.is_fast or type(proc.image_processor).__name__ != "CLIPImageProcessor":
        raise RuntimeError("Use the pinned Transformers 4.57.1 processor for this replay")
    net = (
        LlavaForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation=backend,
            use_safetensors=True,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    lm = net.model.language_model
    if (
        net.config.image_token_index,
        net.generation_config.eos_token_id,
        len(lm.layers),
        lm.config.hidden_size,
        lm.config.num_attention_heads,
    ) != (32000, 2, 32, 4096, 32):
        raise ValueError("The release targets LLaVA-1.5-7B HF")
    if lm.config._attn_implementation != backend:
        raise ValueError("Attention backend mismatch")
    return net, proc

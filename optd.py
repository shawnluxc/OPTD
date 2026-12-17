"""Single-prompt OPTD inference with a fixed three-block decoder."""

import argparse
import hashlib
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel

BASE = "Zhouhhy/TAD-LLaDA-Insturct-Speed"
REVISION = "fa9601b5499342a8ec3b60fdff07c48abad23b90"
BASE_FILES = (
    "config.json",
    "configuration_llada.py",
    "modeling_llada.py",
    "model.safetensors.index.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)
BASE_SHA = "6a41e5aca9184993744845126f5c4e7ea03adc652204fccec8d2b6b7dab7194e"
ADAPTER_SHA = "5dcc2c585f77e6a7ccafe83c029124d0bd48b6cdf91d2ac4bc10d0464f9f01cd"
CONFIG_SHA = "86683c51f457e8cbe0ecf92b3e5a29be208cb2cdbd90622775f887760852c274"
MASK, BLOCK, K = 126336, 32, 3


@dataclass(frozen=True)
class Generation:
    text: str
    tokens: int
    nfe: int

    @property
    def tpf(self):
        return self.tokens / self.nfe


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.digest()


def _adapter(folder):
    folder = Path(folder)
    weights = folder / "adapter_model.safetensors"
    if (
        _digest(folder / "adapter_config.json").hex() != CONFIG_SHA
        or _digest(weights).hex() != ADAPTER_SHA
    ):
        raise ValueError("Expected the original OPTD adapter and configuration. Check SHA256SUMS.")
    return load_file(weights, device="cpu")


def _snapshot(folder):
    if folder is None:
        from huggingface_hub import snapshot_download

        folder = snapshot_download(
            BASE,
            revision=REVISION,
            token=False,
            allow_patterns=[*BASE_FILES, "model-*.safetensors"],
        )
    folder = Path(folder).resolve(strict=True)
    # Validate the custom model code and its configuration before executing it.
    if hashlib.sha256(b"".join(_digest(folder / f) for f in BASE_FILES)).hexdigest() != BASE_SHA:
        raise ValueError(f"Expected the pinned {BASE} snapshot at {REVISION}")
    if (folder / "adapter_config.json").exists():
        raise ValueError("Keep the base model and adapter in separate directories")
    return folder


@torch.no_grad()
def load_model(adapter_dir, *, base_dir=None, device="cuda"):
    """Load the tokenizer and merge OPTD once. Pass None for the base model."""
    from transformers import AutoModel, AutoTokenizer

    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use a CUDA device or CPU")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu for CPU inference.")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("The GPU must support BF16")

    state = _adapter(adapter_dir) if adapter_dir is not None else None
    folder = _snapshot(base_dir)
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = (
        AutoModel.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
        )
        .to(device)
        .eval()
    )
    if state is not None:
        # This adapter has alpha = rank = 128, so the update scale is one.
        for layer in range(32):
            for proj in ("q_proj", "k_proj", "v_proj", "up_proj"):
                name = f"model.transformer.blocks.{layer}.{proj}"
                w = model.get_submodule(name).weight
                a, b = (state[f"base_model.model.{name}.lora_{side}.weight"] for side in "AB")
                w.add_(b.to(w) @ a.to(w))
    return tok, model


def _decode(model, prompt, length):
    """Fill up to three unfinished blocks, opening one new block per forward pass."""
    x = torch.cat([prompt, prompt.new_full((1, length), MASK)], dim=1)
    start = prompt.size(1)
    blocks = x[0, start:].view(-1, BLOCK)
    end = 1
    for step in range(1, length + 1):
        remaining = blocks.eq(MASK).sum(1).tolist()
        if (
            end < len(blocks)
            and remaining[end - 1] <= BLOCK // 2
            and sum(n > 0 for n in remaining[:end]) < K
        ):
            end += 1
        first = next(i for i, n in enumerate(remaining) if n)
        active = blocks[:end]
        masked = active.eq(MASK)
        # Keep the full model input. Only generated positions need probabilities.
        logits = model(x).logits[0, start : start + end * BLOCK]
        ids = logits.argmax(-1)
        probs = logits.softmax(-1, dtype=torch.float64)
        confidence = probs.gather(-1, ids[:, None]).squeeze(-1)
        del logits, probs
        confidence = confidence.view_as(active).masked_fill_(~masked, -torch.inf)
        ids = ids.view_as(active)
        take = confidence >= 0.8
        # The earliest unfinished block must release at least one token.
        take[first, confidence[first].argmax()] = True
        if (ids[take] == MASK).any():
            raise RuntimeError("Model predicted the reserved mask token")
        active[take] = ids[take]
        if end == len(blocks) and not active.eq(MASK).any():
            return x[0, start:].tolist(), step
    raise RuntimeError("Incomplete generation")


def _validate(prompt, length):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Supply a nonempty prompt")
    if type(length) is not int or not 0 < length < 4096 or length % BLOCK:
        raise ValueError("Generation length must be a positive multiple of 32 below 4096")


@torch.inference_mode()
def generate(tokenizer, model, prompt, *, length=256):
    """Generate one answer using the complete chat prompt, without truncation."""
    _validate(prompt, length)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt"
    )
    if ids.eq(MASK).any():
        raise ValueError("The prompt contains the reserved mask token")
    device = model.device
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if device.type == "cuda" else nullcontext():
        output, nfe = _decode(model, ids.to(device), length)
    special = set(tokenizer.all_special_ids)
    return Generation(
        tokenizer.decode(output, skip_special_tokens=True),
        sum(token not in special for token in output),
        nfe,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="One user message or - for stdin")
    mode.add_argument("--verify", action="store_true", help="Verify the adapter offline")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--adapter", type=Path, default=Path("../OPTD-LoRA"))
    source.add_argument("--base-only", action="store_true")
    parser.add_argument("--base-dir", type=Path, help="Local copy of the pinned base model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        if args.verify:
            if args.base_only:
                parser.error("--verify requires the adapter")
            print(f"Verified {len(_adapter(args.adapter)) // 2} LoRA pairs · SHA-256 {ADAPTER_SHA}")
            return
        prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
        _validate(prompt, args.length)
        tok, model = load_model(
            None if args.base_only else args.adapter, base_dir=args.base_dir, device=args.device
        )
        result = generate(tok, model, prompt, length=args.length)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(
            json.dumps(
                {
                    "text": result.text,
                    "output_tokens": result.tokens,
                    "nfe": result.nfe,
                    "tpf": result.tpf,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(result.text)


if __name__ == "__main__":
    main()

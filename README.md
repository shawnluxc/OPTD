# OPTD inference

[Paper](https://arxiv.org/abs/2608.02942) · [TAD](https://github.com/BHmingyang/TAD) · [Pinned 8B base model](https://huggingface.co/Zhouhhy/TAD-LLaDA-Insturct-Speed/tree/fa9601b5499342a8ec3b60fdff07c48abad23b90)

Run the OPTD LoRA adapter with greedy decoding and up to three active 32-token blocks. Use Python 3.10 or 3.11 and a BF16-capable CUDA GPU. The base weights alone require about 16 GB. Leave additional memory for inference.

## Quickstart

The [OPTD LoRA checkpoint](https://huggingface.co/shawnluxc/OPTD-TAD-LLaDA-8B-LoRA) is private. Use a Hugging Face account with read access. Run these commands from the repository root in a fresh Python environment. Skip `hf auth login` if already signed in.

```bash
python -m pip install .
hf auth login
hf download shawnluxc/OPTD-TAD-LLaDA-8B-LoRA adapter_config.json adapter_model.safetensors SHA256SUMS LICENSE \
  --revision eb1c8427ae23d96f825c617bfed6afd189a8592f --local-dir ../OPTD-LoRA
python -m optd --verify
python -m optd --prompt "Explain why the sky looks blue." --json
```

`--verify` checks the weights and configuration offline. For a different download location, pass `--adapter DIR` to both OPTD commands.

## Inference

The first generation downloads the pinned base model from Hugging Face. The loader checks the model code, configuration and tokenizer before executing the custom model code. For offline generation, pass `--base-dir DIR` with a trusted copy of the complete pinned snapshot.

Use `--prompt -` to read from standard input and keep prompts out of shell history. Inference runs locally. The script writes the answer to standard output. JSON output adds the non-special token count, forward passes (NFE) and tokens per forward pass (TPF).

`--length` defaults to 256 and accepts multiples of 32 up to 4,064. The decoder keeps the full input. Sequences beyond the base model's nominal 4,096-token context use extended rotary positions and may require more memory. Use `--base-only` to run without the adapter.

## Citation

```bibtex
@inproceedings{lu2027optd,
  title     = {{OPTD}: On-Policy Transition Distillation with Consistency-Guided
               Adaptive Compression for Few-Step Diffusion Language Models},
  author    = {Lu, Xiaocheng and Zhang, Hualei and Guo, Shuhan and Zhang, Jie and
               Pang, Xiaoyi and Liu, Jian and Li, Haoxi and Gu, Bohai and
               Che, Haoxuan and Guo, Jingcai and Guo, Song},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {To appear},
  url       = {https://arxiv.org/abs/2608.02942}
}
```

## License

The [inference code](LICENSE) and [OPTD LoRA weights](https://huggingface.co/shawnluxc/OPTD-TAD-LLaDA-8B-LoRA/blob/main/LICENSE) are licensed under Apache 2.0. The base model retains its own license.

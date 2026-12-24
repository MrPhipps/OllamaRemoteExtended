# Adding a model from a link

What a user can paste, what is checked, and why a model is refused.

## Overview

### Accepted links

| Input | Read as |
|---|---|
| `mlx-community/Qwen3-1.7B-4bit` | Hugging Face repository, branch `main` |
| `https://huggingface.co/mlx-community/Qwen3-1.7B-4bit` | the same |
| `hf.co/…`, `huggingface.co/…` (no scheme) | the same |
| `…/tree/<rev>`, `…/blob/<rev>/…`, `…/resolve/<rev>/…` | the same, at revision `<rev>` |
| `https://example.com/models/qwen3/` | a direct folder serving MLX files |
| `https://example.com/models/qwen3/config.json` | that file's folder |

Refused: plain `http://`, Hugging Face datasets and Spaces, and `ollama.com` links.

### Why Ollama links are refused on device

Models in the Ollama library are GGUF files for llama.cpp. MLX loads `safetensors` weights, so a GGUF
model cannot run on the phone. Ollama models keep running on a Mac through the app's **Local Ollama**
provider. To run the same model on the phone, add its MLX conversion from Hugging Face (most popular
models have one under `mlx-community`). Ollama registry support is a later phase.

### Direct folders

A plain HTTPS server cannot list a folder, so a direct link must serve files at fixed names:

- required: `config.json`, `tokenizer.json`, `tokenizer_config.json`
- weights: `model.safetensors`, or the shards named in `model.safetensors.index.json`
- optional: the files in ``DirectModelManifest/optionalFiles``

Shard names are read from a remote file, so any name that is not a bare file name is refused
(see ``DirectModelManifest/isSafeFileName(_:)``).

### Checks

``ModelAssessor/assess(_:)`` blocks a model for any ``ModelIssue``:

- GGUF-only, or no `.safetensors` weights at the repository root
- missing `config.json` or `tokenizer.json`, or no `model_type`
- `model_type` not implemented by the installed mlx-swift-lm (checked by the app against `LLMTypeRegistry`)
- weights quantized for another runtime, or with settings MLX cannot run (see below)
- gated repository and no Hugging Face token saved
- the estimated working set does not fit this device (``MemoryEstimate``)

### Weight formats

mlx-swift-lm reads only the MLX `quantization` block of `config.json` (``WeightFormat``). Each setting
in it, the default and every per-layer one, must be one MLX 0.33 can run (``QuantizationScheme``):

| Mode | Bits | Group size |
|---|---|---|
| `affine` (the default) | 1, 2, 3, 4, 5, 6 or 8 | 32, 64 or 128 |
| `mxfp4` | 4 | 32 |
| `mxfp8` | 8 | 32 |
| `nvfp4` | 4 | 16 |

A repository with only a Hugging Face `quantization_config` (GPTQ, AWQ, FP8, bitsandbytes) is refused:
MLX ignores that block, so its packed weights cannot load. With no quantization block the weights are
16- or 32-bit floats. They load, but they are large, so the check adds a note.

### Memory estimate

``MemoryEstimate`` counts the weights plus 15% for activations and KV cache plus 500 MB fixed, and
allows 63% of physical RAM. Those numbers reproduce the minimum RAM chosen by hand for every model in the
built-in catalog (see the `MemoryEstimateTests` suite), so user-added and built-in models are judged alike.
On an iPhone 18 Pro (12 GB) that allows roughly a 5 GB weights file, such as a 4-bit 8B model or a 1-bit 27B one.

import Foundation
@testable import OnDeviceModelSource

/// Trimmed copies of real Hugging Face API responses (fetched 2026-12-18).
enum Fixture {
    static let gigabyte: UInt64 = 1_000_000_000
    /// What an 12 GB iPhone 18 Pro reports (`ProcessInfo.physicalMemory`, about 93% of marketed).
    static let iPhone18ProMemory: UInt64 = 11_160_000_000
    static let iPhone8GBMemory: UInt64 = 7_440_000_000

    static func repo(_ raw: String) -> HuggingFaceRepoID {
        // Fixture ids are valid by construction.
        (try? HuggingFaceRepoID(raw)) ?? { preconditionFailure("bad fixture id \(raw)") }()
    }

    static func data(_ text: String) -> Data { Data(text.utf8) }

    /// `GET /api/models/mlx-community/Qwen3-1.7B-4bit?blobs=true`
    static let qwenInfo = data("""
    {
      "_id": "681b0b2c9c5d0a6f2a3b0c11",
      "id": "mlx-community/Qwen3-1.7B-4bit",
      "private": false,
      "pipeline_tag": "text-generation",
      "library_name": "mlx",
      "tags": ["mlx", "safetensors", "qwen3", "text-generation", "conversational", "4-bit"],
      "sha": "3b1b1768f8f8cf8351c712464f906e86c2b8269e",
      "gated": false,
      "disabled": false,
      "config": {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "quantization_config": {"bits": 4},
                 "tokenizer_config": {"eos_token": "<|im_end|>", "chat_template": "{%- for message in messages %}{%- endfor %}"}},
      "siblings": [
        {"rfilename": ".gitattributes", "size": 1570},
        {"rfilename": "README.md", "size": 873},
        {"rfilename": "added_tokens.json", "size": 707},
        {"rfilename": "config.json", "size": 937},
        {"rfilename": "merges.txt", "size": 1671853},
        {"rfilename": "model.safetensors", "size": 968950000},
        {"rfilename": "model.safetensors.index.json", "size": 49112},
        {"rfilename": "special_tokens_map.json", "size": 613},
        {"rfilename": "tokenizer.json", "size": 11422654},
        {"rfilename": "tokenizer_config.json", "size": 9732},
        {"rfilename": "vocab.json", "size": 2776833}
      ]
    }
    """)

    /// `GET /api/models/unsloth/Qwen3-4B-GGUF?blobs=true`
    static let ggufInfo = data("""
    {
      "id": "unsloth/Qwen3-4B-GGUF",
      "gated": false,
      "library_name": "transformers",
      "tags": ["gguf", "qwen3"],
      "config": {"model_type": "qwen3"},
      "siblings": [
        {"rfilename": ".gitattributes", "size": 3083},
        {"rfilename": "Qwen3-4B-Q4_K_M.gguf", "size": 2497281312},
        {"rfilename": "Qwen3-4B-Q8_0.gguf", "size": 4280405792},
        {"rfilename": "README.md", "size": 4000}
      ]
    }
    """)

    /// `GET /api/models/meta-llama/Llama-3.2-1B-Instruct?blobs=true`
    static let gatedLlamaInfo = data("""
    {
      "id": "meta-llama/Llama-3.2-1B-Instruct",
      "gated": "manual",
      "library_name": "transformers",
      "tags": ["transformers", "safetensors", "llama", "text-generation"],
      "siblings": [
        {"rfilename": "config.json", "size": 877},
        {"rfilename": "generation_config.json", "size": 189},
        {"rfilename": "model.safetensors", "size": 2471645608},
        {"rfilename": "original/consolidated.00.pth", "size": 2471677246},
        {"rfilename": "original/tokenizer.model", "size": 2183982},
        {"rfilename": "special_tokens_map.json", "size": 296},
        {"rfilename": "tokenizer.json", "size": 9085657},
        {"rfilename": "tokenizer_config.json", "size": 54528}
      ]
    }
    """)

    static let qwenConfig = data("""
    {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "max_position_embeddings": 40960,
     "quantization": {"group_size": 64, "bits": 4}, "quantization_config": {"group_size": 64, "bits": 4}}
    """)

    static let llamaConfig = data("""
    {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "max_position_embeddings": 131072, "torch_dtype": "bfloat16"}
    """)

    /// A GPTQ checkpoint: Hugging Face `quantization_config` only, no MLX `quantization`.
    static let gptqConfig = data("""
    {"model_type": "qwen3", "max_position_embeddings": 40960,
     "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": false}}
    """)

    /// MLX mixed precision: 8-bit head, unquantized norm, 4-bit everywhere else.
    static let mixedPrecisionConfig = data("""
    {"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4, "mode": "affine",
     "lm_head": {"group_size": 64, "bits": 8}, "model.layers.0.self_attn.q_norm": false}}
    """)

    static let gemmaVisionConfig = data("""
    {"model_type": "gemma3", "text_config": {"model_type": "gemma3_text", "max_position_embeddings": 131072},
     "quantization": {"bits": 4, "group_size": 64}}
    """)

    static let shardIndex = data("""
    {"metadata": {"total_size": 8000000000},
     "weight_map": {"lm_head.weight": "model-00002-of-00002.safetensors",
                    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "model.norm.weight": "model-00002-of-00002.safetensors"}}
    """)

    static let maliciousShardIndex = data("""
    {"weight_map": {"a": "../../Library/Preferences/evil.safetensors"}}
    """)

    static func info(_ data: Data) throws -> HuggingFaceModelInfo {
        try JSONDecoder().decode(HuggingFaceModelInfo.self, from: data)
    }
}

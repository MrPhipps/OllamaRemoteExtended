import Foundation

/// One file in a model repository or folder.
public struct RepositoryFile: Hashable, Sendable, Codable {
    /// Path relative to the repository root, e.g. `model.safetensors`.
    public let path: String
    /// Size in bytes, when the source reports it.
    public let size: Int64?

    public init(path: String, size: Int64?) {
        self.path = path
        self.size = size
    }

    var fileName: Substring { path.split(separator: "/").last ?? Substring(path) }
    var isInSubfolder: Bool { path.contains("/") }
}

/// Whether a Hugging Face repository asks users to accept terms before download.
public enum GatedAccess: Hashable, Sendable {
    case open
    /// Access is granted automatically once the user accepts on the website.
    case automatic
    /// The owner approves each request by hand.
    case manual
}

/// The parts of `GET https://huggingface.co/api/models/{owner}/{name}/revision/{revision}?blobs=true`
/// this app reads.
public struct HuggingFaceModelInfo: Decodable, Sendable, Equatable {
    public let id: String
    public let sha: String?
    public let gated: GatedAccess
    public let isPrivate: Bool
    public let isDisabled: Bool
    public let libraryName: String?
    public let pipelineTag: String?
    public let tags: [String]
    public let files: [RepositoryFile]
    /// The Hub copies `tokenizer_config.json` into the API response; this is
    /// whether it has a `chat_template`.
    public let tokenizerHasChatTemplate: Bool

    /// Whether the repository ships a chat template, in the tokenizer config or
    /// as its own file.
    public var hasChatTemplate: Bool {
        tokenizerHasChatTemplate
            || files.contains { ["chat_template.jinja", "chat_template.json"].contains($0.path) }
    }

    private enum CodingKeys: String, CodingKey {
        case id, sha, gated, tags, siblings, config
        case isPrivate = "private"
        case isDisabled = "disabled"
        case libraryName = "library_name"
        case pipelineTag = "pipeline_tag"
    }

    private struct Sibling: Decodable {
        let rfilename: String
        let size: Int64?
    }

    private struct APIConfig: Decodable {
        struct TokenizerConfig: Decodable {
            let chatTemplate: ChatTemplate?
            enum CodingKeys: String, CodingKey { case chatTemplate = "chat_template" }
        }
        /// A template is a string, or a list of named templates; only presence matters.
        struct ChatTemplate: Decodable {
            init(from decoder: any Decoder) throws {}
        }
        let tokenizerConfig: TokenizerConfig?
        enum CodingKeys: String, CodingKey { case tokenizerConfig = "tokenizer_config" }
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        sha = try container.decodeIfPresent(String.self, forKey: .sha)
        isPrivate = try container.decodeIfPresent(Bool.self, forKey: .isPrivate) ?? false
        isDisabled = try container.decodeIfPresent(Bool.self, forKey: .isDisabled) ?? false
        libraryName = try container.decodeIfPresent(String.self, forKey: .libraryName)
        pipelineTag = try container.decodeIfPresent(String.self, forKey: .pipelineTag)
        tags = try container.decodeIfPresent([String].self, forKey: .tags) ?? []
        let siblings = try container.decodeIfPresent([Sibling].self, forKey: .siblings) ?? []
        files = siblings.map { RepositoryFile(path: $0.rfilename, size: $0.size) }
        let config = try? container.decodeIfPresent(APIConfig.self, forKey: .config)
        tokenizerHasChatTemplate = config?.tokenizerConfig?.chatTemplate != nil

        // The Hub sends `false` for open repositories and "auto" / "manual" otherwise.
        if let flag = try? container.decode(Bool.self, forKey: .gated) {
            gated = flag ? .automatic : .open
        } else {
            switch try container.decodeIfPresent(String.self, forKey: .gated) {
            case "manual"?: gated = .manual
            case nil: gated = .open
            case .some: gated = .automatic
            }
        }
    }

    /// The API address for a repository at a revision.
    public static func apiURL(repo: HuggingFaceRepoID, revision: String) -> URL? {
        let revisionPart = revision.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? revision
        return URL(string: "https://huggingface.co/api/models/\(repo.rawValue)/revision/\(revisionPart)?blobs=true")
    }

    /// The download address of one file at a revision.
    public static func fileURL(repo: HuggingFaceRepoID, revision: String, path: String) -> URL? {
        let revisionPart = revision.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? revision
        let pathPart = path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? path
        return URL(string: "https://huggingface.co/\(repo.rawValue)/resolve/\(revisionPart)/\(pathPart)")
    }
}

/// What this app reads from a model's `config.json`.
public struct ModelConfigSummary: Sendable, Equatable {
    /// The architecture key MLX uses to pick an implementation, e.g. `qwen3`.
    public let modelType: String?
    /// How the weights are stored, read from the `quantization` and `quantization_config` blocks.
    public let weightFormat: WeightFormat
    /// Longest context the model was trained for, in tokens.
    public let contextLength: Int?

    public init(modelType: String?, weightFormat: WeightFormat, contextLength: Int?) {
        self.modelType = modelType
        self.weightFormat = weightFormat
        self.contextLength = contextLength
    }

    /// Default weight bits of an MLX-quantized checkpoint; `nil` otherwise.
    public var quantizationBits: Int? {
        guard case .mlx(let quantization) = weightFormat else { return nil }
        return quantization.scheme.bits
    }

    /// Reads a `config.json`. Unknown keys are ignored; a missing key is `nil`.
    public init(configJSON data: Data) throws(ModelMetadataError) {
        guard let object = try? JSONSerialization.jsonObject(with: data),
              let root = object as? [String: Any]
        else { throw .invalidConfig }

        // Multimodal checkpoints keep the language model's settings in `text_config`.
        let text = root["text_config"] as? [String: Any] ?? [:]

        modelType = root["model_type"] as? String
        weightFormat = WeightFormat(quantization: root["quantization"], quantizationConfig: root["quantization_config"])
        let contextKeys = ["max_position_embeddings", "max_sequence_length", "seq_length", "n_positions", "n_ctx"]
        contextLength = contextKeys.lazy.compactMap { (root[$0] ?? text[$0]) as? Int }.first
    }
}

/// How a checkpoint's weights are stored, as far as MLX is concerned.
///
/// mlx-swift-lm reads only the MLX `quantization` block of `config.json`. A Hugging Face
/// `quantization_config` on its own (GPTQ, AWQ, FP8, bitsandbytes) is ignored by MLX,
/// so those weights cannot load.
public enum WeightFormat: Hashable, Sendable {
    /// No quantization block: 16- or 32-bit floating-point weights.
    case unquantized
    /// MLX quantization, with optional per-layer overrides.
    case mlx(MLXQuantization)
    /// Quantized for another runtime; `method` is the `quant_method`, e.g. `gptq`.
    case otherRuntime(method: String)
    /// A `quantization` block MLX cannot decode; the text says what is wrong.
    case unreadable(String)

    init(quantization: Any?, quantizationConfig: Any?) {
        if let block = quantization {
            guard let dictionary = block as? [String: Any] else {
                self = .unreadable("the quantization block is not an object")
                return
            }
            self = MLXQuantization.parse(dictionary).map(WeightFormat.mlx) ?? .unreadable(
                MLXQuantization.parseProblem(dictionary) ?? "the quantization block could not be read"
            )
            return
        }
        if let config = quantizationConfig as? [String: Any] {
            let method = config["quant_method"] as? String ?? "unknown"
            self = .otherRuntime(method: method)
            return
        }
        self = .unquantized
    }
}

/// MLX's quantization modes (`QuantizationMode` in mlx-swift).
public enum MLXQuantizationMode: String, Hashable, Sendable, CaseIterable {
    case affine, mxfp4, mxfp8, nvfp4
}

/// One quantization setting: mode, bits per weight and elements per group.
public struct QuantizationScheme: Hashable, Sendable {
    public let mode: MLXQuantizationMode
    public let bits: Int
    public let groupSize: Int

    public init(mode: MLXQuantizationMode, bits: Int, groupSize: Int) {
        self.mode = mode
        self.bits = bits
        self.groupSize = groupSize
    }

    /// Why MLX cannot run this setting, or `nil` when it can.
    ///
    /// The limits match `quantize` in mlx 0.33 (`mlx/ops.cpp`).
    public var unsupportedReason: String? {
        switch mode {
        case .affine:
            if ![1, 2, 3, 4, 5, 6, 8].contains(bits) {
                return "\(bits)-bit affine weights (MLX supports 1, 2, 3, 4, 5, 6 and 8 bits)"
            }
            if ![32, 64, 128].contains(groupSize) {
                return "a group size of \(groupSize) (MLX supports 32, 64 and 128)"
            }
            return nil
        case .mxfp4, .mxfp8, .nvfp4:
            let expectedBits = mode == .mxfp8 ? 8 : 4
            let expectedGroup = mode == .nvfp4 ? 16 : 32
            if bits != expectedBits || groupSize != expectedGroup {
                return "\(mode.rawValue) with \(bits) bits and groups of \(groupSize) "
                    + "(MLX needs \(expectedBits) bits and groups of \(expectedGroup))"
            }
            return nil
        }
    }

    /// Short label, e.g. `4-bit` or `4-bit MXFP4`.
    public var label: String {
        switch mode {
        case .affine: return "\(bits)-bit"
        case .mxfp4, .mxfp8, .nvfp4: return "\(bits)-bit \(mode.rawValue.uppercased())"
        }
    }
}

/// An MLX `quantization` block: the default setting and any per-layer settings.
public struct MLXQuantization: Hashable, Sendable {
    public let scheme: QuantizationScheme
    /// Layers quantized differently from the default (layers left unquantized are not listed).
    public let layerSchemes: [String: QuantizationScheme]

    public init(scheme: QuantizationScheme, layerSchemes: [String: QuantizationScheme] = [:]) {
        self.scheme = scheme
        self.layerSchemes = layerSchemes
    }

    /// The first setting MLX cannot run, or `nil` when every layer is supported.
    public var unsupportedReason: String? {
        if let reason = scheme.unsupportedReason { return reason }
        return layerSchemes.keys.sorted().lazy.compactMap { layerSchemes[$0]?.unsupportedReason }.first
    }

    /// Keys mlx-swift-lm skips when it reads per-layer settings.
    static let ignoredKeys: Set<String> = ["group_size", "bits", "mode", "quant_method", "linear_class", "quantization_mode"]

    static func parse(_ block: [String: Any]) -> MLXQuantization? {
        guard parseProblem(block) == nil, let scheme = scheme(in: block) else { return nil }
        var layers: [String: QuantizationScheme] = [:]
        for (key, value) in block where !ignoredKeys.contains(key) {
            if let layer = value as? [String: Any], let layerScheme = Self.scheme(in: layer) {
                layers[key] = layerScheme
            }
        }
        return MLXQuantization(scheme: scheme, layerSchemes: layers)
    }

    /// What mlx-swift-lm would fail to decode, or `nil` when the block reads.
    static func parseProblem(_ block: [String: Any]) -> String? {
        if let problem = schemeProblem(in: block) { return problem }
        for key in block.keys.sorted() where !ignoredKeys.contains(key) {
            guard let value = block[key] else { continue }
            if let layer = value as? [String: Any] {
                if let problem = schemeProblem(in: layer) { return "layer \(key): \(problem)" }
            } else if !(value is Bool) {
                return "layer \(key) has a setting MLX cannot read"
            }
        }
        return nil
    }

    private static func schemeProblem(in block: [String: Any]) -> String? {
        guard block["bits"] as? Int != nil else { return "no bits value" }
        guard block["group_size"] as? Int != nil else { return "no group_size value" }
        if let mode = block["mode"] {
            guard let name = mode as? String, MLXQuantizationMode(rawValue: name) != nil else {
                return "an unknown quantization mode (\(mode))"
            }
        }
        return nil
    }

    private static func scheme(in block: [String: Any]) -> QuantizationScheme? {
        guard let bits = block["bits"] as? Int, let groupSize = block["group_size"] as? Int else { return nil }
        let mode = (block["mode"] as? String).flatMap(MLXQuantizationMode.init(rawValue:)) ?? .affine
        return QuantizationScheme(mode: mode, bits: bits, groupSize: groupSize)
    }
}

/// Facts read from a `tokenizer_config.json`.
public enum TokenizerConfigFacts {
    /// Whether the file defines a `chat_template` (a string or a list of named templates).
    public static func hasChatTemplate(_ data: Data) -> Bool {
        guard let object = try? JSONSerialization.jsonObject(with: data),
              let root = object as? [String: Any],
              let template = root["chat_template"]
        else { return false }
        return !(template is NSNull)
    }
}

/// Why repository metadata could not be read.
public enum ModelMetadataError: Error, Equatable, Sendable {
    case invalidConfig
    case invalidSafetensorsIndex
}

/// Files a direct-URL folder must serve, and how to find its weight shards.
public enum DirectModelManifest {
    /// Read first; tells whether the weights are sharded.
    public static let shardIndexFile = "model.safetensors.index.json"
    /// Weights file name when there is no index.
    public static let singleWeightsFile = "model.safetensors"
    /// Needed by every model.
    public static let requiredFiles = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    /// Fetched when present; a 404 is not an error.
    public static let optionalFiles = [
        "special_tokens_map.json", "generation_config.json", "added_tokens.json",
        "chat_template.jinja", "chat_template.json",
    ]

    /// Shard file names listed in a `model.safetensors.index.json`, sorted and unique.
    public static func shardNames(fromIndex data: Data) throws(ModelMetadataError) -> [String] {
        guard let object = try? JSONSerialization.jsonObject(with: data),
              let root = object as? [String: Any],
              let weightMap = root["weight_map"] as? [String: String],
              !weightMap.isEmpty
        else { throw .invalidSafetensorsIndex }
        let names = Set(weightMap.values)
        // Shard names come from a remote file; refuse anything that could leave the folder.
        guard names.allSatisfy(isSafeFileName) else { throw .invalidSafetensorsIndex }
        return names.sorted()
    }

    /// A bare file name: no path separators, no `..`, not hidden.
    public static func isSafeFileName(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && !name.contains("\\") && !name.hasPrefix(".")
    }
}

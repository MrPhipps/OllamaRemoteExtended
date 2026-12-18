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
    /// Weight bits when the checkpoint is quantized (MLX `quantization` or
    /// Hugging Face `quantization_config`).
    public let quantizationBits: Int?
    /// Longest context the model was trained for, in tokens.
    public let contextLength: Int?

    public init(modelType: String?, quantizationBits: Int?, contextLength: Int?) {
        self.modelType = modelType
        self.quantizationBits = quantizationBits
        self.contextLength = contextLength
    }

    /// Reads a `config.json`. Unknown keys are ignored; a missing key is `nil`.
    public init(configJSON data: Data) throws(ModelMetadataError) {
        guard let object = try? JSONSerialization.jsonObject(with: data),
              let root = object as? [String: Any]
        else { throw .invalidConfig }

        // Multimodal checkpoints keep the language model's settings in `text_config`.
        let text = root["text_config"] as? [String: Any] ?? [:]

        modelType = root["model_type"] as? String
        quantizationBits = Self.bits(in: root["quantization"]) ?? Self.bits(in: root["quantization_config"])
        let contextKeys = ["max_position_embeddings", "max_sequence_length", "seq_length", "n_positions", "n_ctx"]
        contextLength = contextKeys.lazy.compactMap { (root[$0] ?? text[$0]) as? Int }.first
    }

    private static func bits(in value: Any?) -> Int? {
        (value as? [String: Any])?["bits"] as? Int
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

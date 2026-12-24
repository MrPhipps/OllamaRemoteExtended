import Foundation

/// Where an on-device model's files come from.
///
/// Build one with ``parse(_:)`` from whatever the user pasted into Settings.
public enum ModelReference: Hashable, Sendable, Codable {
    /// A Hugging Face model repository at a revision (branch, tag or commit).
    case huggingFace(repo: HuggingFaceRepoID, revision: String)
    /// An HTTPS folder that serves MLX model files (`config.json`, tokenizer
    /// files and `*.safetensors`) at fixed names below it.
    case directURL(URL)

    /// The revision used when a Hugging Face link names none.
    public static let defaultRevision = "main"

    /// A page a person can open to see the model.
    public var webURL: URL {
        switch self {
        case .huggingFace(let repo, let revision):
            let base = "https://huggingface.co/\(repo.rawValue)"
            let suffix = revision == Self.defaultRevision ? "" : "/tree/\(revision)"
            // Built from validated parts, so it is always a valid URL.
            return URL(string: base + suffix) ?? URL(fileURLWithPath: "/")
        case .directURL(let url):
            return url
        }
    }

    /// Short text naming the source, e.g. `Hugging Face` or the URL's host.
    public var sourceName: String {
        switch self {
        case .huggingFace:
            return "Hugging Face"
        case .directURL(let url):
            return url.host ?? url.absoluteString
        }
    }

    /// Reads a model reference from text the user typed or pasted.
    ///
    /// Accepted forms:
    /// - `owner/name` — a Hugging Face repository id
    /// - `https://huggingface.co/owner/name`, optionally followed by
    ///   `/tree/<revision>`, `/blob/<revision>/…` or `/resolve/<revision>/…`
    /// - the same without `https://`, and `hf.co` in place of `huggingface.co`
    /// - any other `https://` URL of a folder holding MLX files; a link to one
    ///   of its files (such as `…/config.json`) means that file's folder
    public static func parse(_ input: String) throws(ModelReferenceError) -> ModelReference {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw .empty }

        if !text.contains("://") {
            let lowered = text.lowercased()
            let knownHostPrefixes = HuggingFaceRepoID.hosts.map { $0 + "/" } + OllamaLibrary.hosts.map { $0 + "/" }
            if knownHostPrefixes.contains(where: lowered.hasPrefix) {
                return try parseURL("https://" + text)
            }
            return .huggingFace(repo: try HuggingFaceRepoID(text), revision: defaultRevision)
        }
        return try parseURL(text)
    }

    private static func parseURL(_ text: String) throws(ModelReferenceError) -> ModelReference {
        guard let components = URLComponents(string: text),
              let scheme = components.scheme?.lowercased(),
              let host = components.host?.lowercased(), !host.isEmpty
        else { throw .unrecognized(text) }

        guard scheme == "https" else { throw .notHTTPS(text) }

        let path = components.path.split(separator: "/").map(String.init)

        if HuggingFaceRepoID.hosts.contains(host) {
            return try parseHuggingFacePath(path, original: text)
        }
        if OllamaLibrary.hosts.contains(host) {
            throw .ollamaLibrary(path.last ?? text)
        }

        // A plain HTTPS folder. Drop query/fragment; a link to a file means its folder.
        var folder = components
        folder.query = nil
        folder.fragment = nil
        var folderPath = path
        if let last = folderPath.last, Self.isModelFileName(last) {
            folderPath.removeLast()
        }
        folder.path = folderPath.isEmpty ? "" : "/" + folderPath.joined(separator: "/")
        // Rebuild from the string so equal links compare equal (URL equality
        // also compares how the URL was constructed).
        guard let string = folder.string, let url = URL(string: string) else { throw .unrecognized(text) }
        return .directURL(url)
    }

    private static func parseHuggingFacePath(
        _ path: [String],
        original: String
    ) throws(ModelReferenceError) -> ModelReference {
        guard let first = path.first else { throw .unrecognized(original) }
        switch first {
        case "datasets", "spaces":
            throw .notAModelRepository(original)
        case "models", "api", "docs", "settings", "organizations", "collections", "papers", "blog":
            throw .unrecognized(original)
        default:
            break
        }
        guard path.count >= 2 else { throw .unrecognized(original) }

        let repo = try HuggingFaceRepoID(path[0] + "/" + path[1])
        var revision = defaultRevision
        if path.count >= 4, ["tree", "blob", "resolve"].contains(path[2]) {
            revision = path[3]
            guard Self.isValidRevision(revision) else { throw .invalidRevision(revision) }
        }
        return .huggingFace(repo: repo, revision: revision)
    }

    /// File extensions found in an MLX model folder. Only these mark a link as a
    /// file link; a folder name like `qwen3-1.7b-4bit` contains a dot too.
    static let modelFileExtensions = [".json", ".safetensors", ".jinja", ".txt", ".md", ".model", ".gguf"]

    static func isModelFileName(_ name: String) -> Bool {
        let lowered = name.lowercased()
        return modelFileExtensions.contains { lowered.hasSuffix($0) }
    }

    static func isValidRevision(_ revision: String) -> Bool {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_."))
        return !revision.isEmpty
            && revision.count <= 128
            && revision.unicodeScalars.allSatisfy(allowed.contains)
            && !revision.hasPrefix(".")
    }
}

/// A Hugging Face repository id, `owner/name`, checked against the Hub's naming rules.
public struct HuggingFaceRepoID: Hashable, Sendable, Codable, CustomStringConvertible {
    public let owner: String
    public let name: String

    /// Hosts that serve Hugging Face repositories.
    static let hosts: Set<String> = ["huggingface.co", "www.huggingface.co", "hf.co"]

    public init(_ rawValue: String) throws(ModelReferenceError) {
        let parts = rawValue.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard parts.count == 2,
              Self.isValidPart(parts[0]),
              Self.isValidPart(parts[1])
        else { throw .invalidRepositoryID(rawValue) }
        owner = parts[0]
        name = parts[1]
    }

    public var rawValue: String { owner + "/" + name }
    public var description: String { rawValue }

    /// Saved as `"owner/name"` and checked again when read back.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        do {
            try self.init(raw)
        } catch {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "Invalid Hugging Face repository id: \(raw)")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }

    /// Letters, digits, `-`, `_` and `.`; no leading or trailing `-`/`.`; at most 96 characters.
    private static func isValidPart(_ part: String) -> Bool {
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
        guard !part.isEmpty, part.count <= 96,
              part.unicodeScalars.allSatisfy(allowed.contains),
              let first = part.first, let last = part.last
        else { return false }
        return !"-.".contains(first) && !"-.".contains(last) && !part.contains("..")
    }
}

/// The Ollama model library (ollama.com). Its models are GGUF files, which MLX
/// cannot run; they run on a Mac through the Local Ollama provider.
enum OllamaLibrary {
    static let hosts: Set<String> = ["ollama.com", "www.ollama.com", "registry.ollama.ai"]
}

/// Why text could not be read as a model reference.
public enum ModelReferenceError: Error, Equatable, Sendable {
    case empty
    case notHTTPS(String)
    case unrecognized(String)
    case invalidRepositoryID(String)
    case invalidRevision(String)
    case notAModelRepository(String)
    /// An ollama.com link. Ollama models are GGUF files, which run on a Mac, not on device with MLX.
    case ollamaLibrary(String)

    /// A sentence the Settings screen can show as is.
    public var message: String {
        switch self {
        case .empty:
            return "Enter a Hugging Face repository (owner/name) or a model URL."
        case .notHTTPS:
            return "Use an https:// link. Models are not downloaded over plain HTTP."
        case .unrecognized(let text):
            return "\"\(text)\" is not a model link this app understands."
        case .invalidRepositoryID(let text):
            return "\"\(text)\" is not a valid Hugging Face repository id. It should look like owner/name."
        case .invalidRevision(let revision):
            return "\"\(revision)\" is not a valid branch, tag or commit."
        case .notAModelRepository:
            return "That link is a Hugging Face dataset or Space, not a model."
        case .ollamaLibrary(let name):
            return "Ollama models such as \(name) run on your Mac through Local Ollama. "
                + "To run a model on this device, add its MLX version from Hugging Face (for example from mlx-community)."
        }
    }
}

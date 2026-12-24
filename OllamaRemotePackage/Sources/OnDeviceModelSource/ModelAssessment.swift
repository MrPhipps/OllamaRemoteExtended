import Foundation

/// Whether the installed MLX library implements a `model_type`.
///
/// The answer comes from mlx-swift-lm's `LLMTypeRegistry` at run time, so this
/// module stays free of MLX.
public enum ArchitectureSupport: Hashable, Sendable {
    case supported
    case unsupported
    /// The config named no `model_type`, or the check could not run.
    case unknown
}

/// A reason a model cannot be added. Any one of these blocks the download.
public enum ModelIssue: Hashable, Sendable {
    /// Only `.gguf` files: llama.cpp / Ollama format, which MLX cannot load.
    case ggufOnly
    /// No `*.safetensors` weights at the top of the repository.
    case noSafetensorsWeights
    case missingConfig
    case missingTokenizer
    case missingModelType
    case unsupportedArchitecture(String)
    /// Quantized for another runtime (GPTQ, AWQ, FP8, bitsandbytes); MLX ignores that format.
    case otherRuntimeQuantization(method: String)
    /// MLX quantization with settings MLX cannot run, or a block it cannot read.
    case unsupportedQuantization(String)
    /// The repository needs accepted terms and no Hugging Face token is saved.
    case gatedNeedsToken
    case disabled
    case tooLargeForDevice(requiredBytes: Int64, deviceMemoryBytes: UInt64)

    public var message: String {
        switch self {
        case .ggufOnly:
            return "This repository only has GGUF files (the llama.cpp / Ollama format). "
                + "On-device models need MLX weights; look for an MLX version, for example on mlx-community."
        case .noSafetensorsWeights:
            return "No .safetensors weights were found at the top of the repository."
        case .missingConfig:
            return "The repository has no config.json."
        case .missingTokenizer:
            return "The repository has no tokenizer.json."
        case .missingModelType:
            return "config.json does not say which model architecture this is (model_type)."
        case .unsupportedArchitecture(let type):
            return "The \(type) architecture is not supported by this app's MLX version."
        case .otherRuntimeQuantization(let method):
            return "These weights are quantized with \(method.uppercased()) for other runtimes, which MLX cannot load. "
                + "Look for an MLX version (for example on mlx-community), or use the unquantized model."
        case .unsupportedQuantization(let detail):
            return "MLX cannot run this quantization: \(detail)."
        case .gatedNeedsToken:
            return "This model asks you to accept its terms on huggingface.co. "
                + "Accept them there, then add a Hugging Face access token in Settings."
        case .disabled:
            return "Hugging Face has disabled this repository."
        case .tooLargeForDevice(let required, let device):
            let need = ByteCountFormatter.string(fromByteCount: required, countStyle: .memory)
            let has = ByteCountFormatter.string(fromByteCount: Int64(clamping: device), countStyle: .memory)
            return "It needs about \(need) of memory while running; this device has \(has) in total."
        }
    }
}

/// Something worth knowing that does not block the download.
public enum ModelNote: Hashable, Sendable {
    /// Full-precision weights: slow and large on a phone.
    case notQuantized
    /// The tokenizer has no chat template, so replies may be poor.
    case noChatTemplate
    /// Gated; the saved Hugging Face token will be sent.
    case usesSavedToken
    /// The source did not report every file size, so the size is a lower bound.
    case sizeIncomplete
    /// Built for vision input; only its text part is used here.
    case visionModel

    public var message: String {
        switch self {
        case .notQuantized:
            return "Weights are not quantized, so it is large and slow on a phone. A 4-bit version is usually a better fit."
        case .noChatTemplate:
            return "No chat template was found; replies may not follow the conversation well."
        case .usesSavedToken:
            return "Your saved Hugging Face token will be used to download it."
        case .sizeIncomplete:
            return "Some file sizes are unknown, so the real size may be larger."
        case .visionModel:
            return "This is a vision model; only text chat is supported."
        }
    }
}

/// The verdict on one repository: can this device download and run it?
public struct ModelAssessment: Hashable, Sendable {
    public let reference: ModelReference
    public let displayName: String
    public let parameterLabel: String?
    public let modelType: String?
    public let quantizationBits: Int?
    /// How the weights are stored; decides the precision label.
    public let weightFormat: WeightFormat
    public let contextLength: Int?
    /// Bytes of the files that will be downloaded (weights, configs, tokenizer).
    public let downloadBytes: Int64
    /// Smallest marketed device RAM, in GB, that can run it.
    public let minimumDeviceMemoryGB: Int
    public let issues: [ModelIssue]
    public let notes: [ModelNote]

    public var isRunnable: Bool { issues.isEmpty }

    /// Human label for the weight precision, e.g. `4-bit` or `Full precision`.
    public var quantizationLabel: String {
        switch weightFormat {
        case .unquantized: return "Full precision"
        case .mlx(let quantization): return quantization.scheme.label
        case .otherRuntime(let method): return method.uppercased()
        case .unreadable: return "Unknown"
        }
    }
}

/// Everything ``ModelAssessor/assess(_:)`` needs, gathered by the shell.
public struct AssessmentInput: Sendable {
    public var reference: ModelReference
    public var files: [RepositoryFile]
    public var config: ModelConfigSummary?
    public var architecture: ArchitectureSupport
    public var gated: GatedAccess
    public var isDisabled: Bool
    public var hasToken: Bool
    public var hasChatTemplate: Bool
    public var tags: [String]
    public var physicalMemoryBytes: UInt64

    public init(
        reference: ModelReference,
        files: [RepositoryFile],
        config: ModelConfigSummary?,
        architecture: ArchitectureSupport,
        gated: GatedAccess = .open,
        isDisabled: Bool = false,
        hasToken: Bool = false,
        hasChatTemplate: Bool = true,
        tags: [String] = [],
        physicalMemoryBytes: UInt64
    ) {
        self.reference = reference
        self.files = files
        self.config = config
        self.architecture = architecture
        self.gated = gated
        self.isDisabled = isDisabled
        self.hasToken = hasToken
        self.hasChatTemplate = hasChatTemplate
        self.tags = tags
        self.physicalMemoryBytes = physicalMemoryBytes
    }
}

/// Pure rules that turn repository facts into a ``ModelAssessment``.
public enum ModelAssessor {
    /// File patterns the MLX loader reads. Matches `MLXHub.modelFilePatterns` in the app.
    public static let downloadedExtensions = [".safetensors", ".json", ".jinja"]

    public static func assess(_ input: AssessmentInput) -> ModelAssessment {
        let topLevel = input.files.filter { !$0.isInSubfolder }
        let names = Set(topLevel.map { String($0.fileName) })
        let hasSafetensors = topLevel.contains { $0.path.hasSuffix(".safetensors") }
        let hasGGUF = input.files.contains { $0.path.lowercased().hasSuffix(".gguf") }

        var issues: [ModelIssue] = []
        var notes: [ModelNote] = []

        if input.isDisabled { issues.append(.disabled) }

        if !hasSafetensors {
            issues.append(hasGGUF ? .ggufOnly : .noSafetensorsWeights)
        }
        if !names.contains("config.json") { issues.append(.missingConfig) }
        if !names.contains("tokenizer.json") { issues.append(.missingTokenizer) }

        if names.contains("config.json") {
            switch (input.config?.modelType, input.architecture) {
            case (nil, _):
                issues.append(.missingModelType)
            case (let type?, .unsupported):
                issues.append(.unsupportedArchitecture(type))
            case (_?, .supported), (_?, .unknown):
                break
            }
        }

        switch input.gated {
        case .open:
            break
        case .automatic, .manual:
            if input.hasToken { notes.append(.usesSavedToken) } else { issues.append(.gatedNeedsToken) }
        }

        let downloaded = topLevel.filter { file in downloadedExtensions.contains { file.path.hasSuffix($0) } }
        let downloadBytes = downloaded.reduce(Int64(0)) { $0 + ($1.size ?? 0) }
        if downloaded.contains(where: { $0.size == nil }) { notes.append(.sizeIncomplete) }

        let weightBytes = downloaded
            .filter { $0.path.hasSuffix(".safetensors") }
            .reduce(Int64(0)) { $0 + ($1.size ?? 0) }
        let memory = MemoryEstimate(weightBytes: weightBytes)
        if hasSafetensors, weightBytes > 0, !memory.fits(physicalMemoryBytes: input.physicalMemoryBytes) {
            issues.append(.tooLargeForDevice(
                requiredBytes: memory.workingSetBytes,
                deviceMemoryBytes: input.physicalMemoryBytes
            ))
        }

        let weightFormat = input.config?.weightFormat ?? .unquantized
        switch weightFormat {
        case .unquantized:
            if hasSafetensors { notes.append(.notQuantized) }
        case .mlx(let quantization):
            if let reason = quantization.unsupportedReason { issues.append(.unsupportedQuantization(reason)) }
        case .otherRuntime(let method):
            issues.append(.otherRuntimeQuantization(method: method))
        case .unreadable(let reason):
            issues.append(.unsupportedQuantization(reason))
        }
        if !input.hasChatTemplate { notes.append(.noChatTemplate) }
        if input.tags.contains(where: { ["image-text-to-text", "vision"].contains($0) }) {
            notes.append(.visionModel)
        }

        let name = displayName(for: input.reference)
        return ModelAssessment(
            reference: input.reference,
            displayName: name,
            parameterLabel: parameterLabel(in: name),
            modelType: input.config?.modelType,
            quantizationBits: input.config?.quantizationBits,
            weightFormat: weightFormat,
            contextLength: input.config?.contextLength,
            downloadBytes: downloadBytes,
            minimumDeviceMemoryGB: memory.minimumDeviceMemoryGB,
            issues: issues,
            notes: notes
        )
    }

    /// The repository or folder name, e.g. `Qwen3-1.7B-4bit`.
    public static func displayName(for reference: ModelReference) -> String {
        switch reference {
        case .huggingFace(let repo, _):
            return repo.name
        case .directURL(let url):
            let last = url.lastPathComponent
            return last.isEmpty || last == "/" ? (url.host ?? url.absoluteString) : last
        }
    }

    /// The parameter count written in a model name, e.g. `1.7B` from `Qwen3-1.7B-4bit`.
    public static func parameterLabel(in name: String) -> String? {
        // A number followed by B or M, not inside a longer word ("4bit" is not "4B").
        let characters = Array(name)
        var index = 0
        while index < characters.count {
            guard characters[index].isNumber,
                  index == 0 || !characters[index - 1].isLetter && !characters[index - 1].isNumber && characters[index - 1] != "."
            else { index += 1; continue }
            var end = index
            while end < characters.count, characters[end].isNumber || characters[end] == "." { end += 1 }
            if end < characters.count, "BbMm".contains(characters[end]) {
                let after = end + 1
                if after == characters.count || !characters[after].isLetter {
                    let number = String(characters[index..<end])
                    return number + String(characters[end]).uppercased()
                }
            }
            index = end
        }
        return nil
    }
}

/// Memory needed to run a model, and the smallest device that has it.
public struct MemoryEstimate: Hashable, Sendable {
    public let weightBytes: Int64

    /// Activations and the first stretch of KV cache, on top of the weights.
    static let activationOverhead = 1.15
    static let fixedOverheadBytes: Int64 = 500_000_000
    /// Share of physical RAM an app with the increased-memory-limit entitlement
    /// can count on. Calibrated against the app's built-in catalog.
    static let usableFraction = 0.63
    /// Marketed RAM sizes of iPhones and iPads, in GB.
    static let deviceTiersGB = [4, 6, 8, 12, 16, 24, 32]

    public init(weightBytes: Int64) {
        self.weightBytes = weightBytes
    }

    public var workingSetBytes: Int64 {
        Int64(Double(weightBytes) * Self.activationOverhead) + Self.fixedOverheadBytes
    }

    public func fits(physicalMemoryBytes: UInt64) -> Bool {
        Double(workingSetBytes) <= Double(physicalMemoryBytes) * Self.usableFraction
    }

    /// Devices report a little under their marketed RAM (`ProcessInfo.physicalMemory`).
    static let reportedFraction = 0.93

    /// Smallest marketed RAM size, in GB, that fits. Beyond the largest known
    /// tier, the exact size needed, rounded up.
    public var minimumDeviceMemoryGB: Int {
        for tier in Self.deviceTiersGB {
            let reported = UInt64(Double(tier) * 1_000_000_000 * Self.reportedFraction)
            if fits(physicalMemoryBytes: reported) { return tier }
        }
        let gigabytes = Double(workingSetBytes) / Self.usableFraction / Self.reportedFraction / 1_000_000_000
        return Int(gigabytes.rounded(.up))
    }
}

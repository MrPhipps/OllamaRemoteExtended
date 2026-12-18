import Foundation
import FoundationModels
import MLX
import MLXFoundationModels
import MLXLLM
import MLXLMCommon

/// Runs MLX models on device through Apple's Foundation Models session API
/// (`LanguageModelSession`), using mlx-swift-lm's `MLXLanguageModel` bridge (iOS 27).
public actor OnDeviceProvider: LLMProvider {
    public let configuration: AnyProviderConfiguration

    private var loadedLanguageModel: MLXLanguageModel?
    private var loadedModelId: String?
    private var currentTask: Task<Void, Never>?

    /// Reply length when the request does not set one. Large enough for a full
    /// answer; the user can always stop generation.
    static let defaultMaxTokens = 2048
    /// Upper bound on the conversation sent to the model, in tokens. The Foundation
    /// Models bridge has no rotating KV cache, so the oldest turns are dropped
    /// instead, before memory grows until iOS terminates the app.
    static let maxKVTokens = 8192
    /// Rough characters per token for English text, used to size the history.
    static let charactersPerToken = 4
    /// Freed MLX buffers kept for reuse. Small, so memory goes back to iOS.
    static let bufferCacheLimitBytes = 64 * 1024 * 1024

    public init(configuration: AnyProviderConfiguration = .onDevice(OnDeviceConfig())) {
        self.configuration = configuration
        Memory.cacheLimit = Self.bufferCacheLimitBytes
    }

    public func testConnection() async throws -> Bool {
        let hasModels = await MainActor.run {
            !LocalModelManager.shared.downloadedModels.isEmpty
        }
        return hasModels
    }

    public func cancelCurrentRequest() {
        currentTask?.cancel()
        currentTask = nil
    }

    public func fetchModels() async throws -> [LLMModel] {
        let (models, downloadedIds) = await MainActor.run {
            (LocalModelManager.shared.allModels, LocalModelManager.shared.downloadedModels)
        }

        return models
            .filter { downloadedIds.contains($0.id) }
            .map { model in
                LLMModel(
                    id: model.id,
                    name: model.displayName,
                    provider: .onDevice,
                    contextLength: min(model.contextLength, Self.maxKVTokens),
                    isFree: true
                )
            }
    }

    public func chat(request: ChatRequest) async throws -> ChatResponse {
        var fullContent = ""
        var usage: StreamChunk.TokenUsage?

        for try await chunk in chatStream(request: request) {
            fullContent += chunk.delta
            if chunk.isFinished {
                usage = chunk.usage
            }
        }

        return ChatResponse(
            content: fullContent,
            finishReason: .stop,
            usage: usage
        )
    }

    public func chatStream(request: ChatRequest) -> AsyncThrowingStream<StreamChunk, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let found = await MainActor.run { LocalModelManager.shared.model(id: request.model) }
                    guard let localModel = found else {
                        throw OnDeviceError.modelNotFound(request.model)
                    }

                    guard localModel.format == .mlx else {
                        throw OnDeviceError.formatNotSupported("Only MLX format is supported")
                    }

                    guard localModel.huggingFaceId != nil || localModel.directBaseURL != nil else {
                        throw OnDeviceError.modelNotFound("No download source for \(localModel.displayName)")
                    }

                    try await self.runMLXInference(
                        model: localModel,
                        request: request,
                        continuation: continuation
                    )
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            currentTask = task

            continuation.onTermination = { @Sendable _ in
                task.cancel()
            }
        }
    }

    private func runMLXInference(
        model: LocalModel,
        request: ChatRequest,
        continuation: AsyncThrowingStream<StreamChunk, Error>.Continuation
    ) async throws {
        let languageModel = try await languageModel(for: model)
        let transcript = try Self.transcript(from: request.messages)
        let maxTokens = request.maxTokens ?? Self.defaultMaxTokens
        let history = Self.trimmedHistory(
            transcript.history,
            prompt: transcript.prompt,
            systemPrompt: request.systemPrompt,
            budgetTokens: Self.maxKVTokens - maxTokens
        )

        // No `.reasoning` capability is declared, so the bridge renders Qwen 3 /
        // Bonsai templates with thinking off: a direct answer, not hidden reasoning.
        let session = LanguageModelSession(
            model: languageModel,
            tools: [],
            transcript: Self.foundationTranscript(history: history, systemPrompt: request.systemPrompt)
        )
        let options = GenerationOptions(
            temperature: request.temperature ?? 0.7,
            maximumResponseTokens: maxTokens
        )

        var chunkCount = 0
        var emitted = ""
        var thinkFilter = ThinkTagFilter()

        // Snapshots carry the whole reply so far; forward only the new suffix.
        for try await snapshot in session.streamResponse(to: transcript.prompt, options: options) {
            try Task.checkCancellation()

            let delta = AppleIntelligenceProvider.delta(from: emitted, to: snapshot.content)
            emitted = snapshot.content
            guard !delta.isEmpty else { continue }
            chunkCount += 1
            // Kept as a safety net for templates that still emit <think> blocks.
            let visible = thinkFilter.consume(delta)
            guard !visible.isEmpty else { continue }
            continuation.yield(StreamChunk(delta: visible, isFinished: false, usage: nil))
        }

        let remainder = thinkFilter.finish()
        if !remainder.isEmpty {
            continuation.yield(StreamChunk(delta: remainder, isFinished: false, usage: nil))
        }

        // Send final chunk with usage info
        let finalChunk = StreamChunk(
            delta: "",
            isFinished: true,
            usage: StreamChunk.TokenUsage(
                promptTokens: 0, // Not reported through the session API
                completionTokens: chunkCount, // Streamed updates, close to tokens
                totalTokens: chunkCount
            )
        )
        continuation.yield(finalChunk)
        continuation.finish()
    }

    /// Returns the model, loading it (and first unloading any other) as needed.
    private func languageModel(for model: LocalModel) async throws -> MLXLanguageModel {
        if loadedModelId == model.id, let loadedLanguageModel {
            return loadedLanguageModel
        }

        // Release the previous model before loading the next one; two models at once
        // is the most common way to run out of memory on a phone.
        if let loadedLanguageModel {
            await loadedLanguageModel.evict()
        }
        loadedLanguageModel = nil
        loadedModelId = nil
        Memory.clearCache()

        try Self.checkMemory(for: model)

        let token = model.isUserAdded ? await HuggingFaceToken.load() : nil
        let weights = Self.weightsDirectory(for: model)
        let languageModel = MLXLanguageModel(
            configuration: try Self.modelConfiguration(for: model),
            weightsLocation: { _ in weights },
            load: { _, _ in try await Self.loadContainer(for: model, token: token) }
        )
        // Load now so a bad download or unsupported architecture fails here,
        // with its own error, rather than mid-stream.
        try await languageModel.preload()

        loadedLanguageModel = languageModel
        loadedModelId = model.id
        return languageModel
    }

    private static func modelConfiguration(for model: LocalModel) throws -> ModelConfiguration {
        if model.directBaseURL != nil {
            return ModelConfiguration(directory: UserModelStore.directory(forModelId: model.id))
        }
        guard let huggingFaceId = model.huggingFaceId else {
            throw OnDeviceError.modelNotFound(model.displayName)
        }
        return ModelConfiguration(id: huggingFaceId, revision: model.revision ?? "main")
    }

    /// Where the weights are on disk; the bridge uses it for availability and disk space.
    private static func weightsDirectory(for model: LocalModel) -> URL {
        LocalModelManager.filesDirectory(of: model) ?? UserModelStore.rootDirectory
    }

    /// Loads from the user model folder (direct links) or the Hub cache.
    private static func loadContainer(for model: LocalModel, token: String?) async throws -> ModelContainer {
        if model.directBaseURL != nil {
            return try await MLXHub.loadContainer(directory: UserModelStore.directory(forModelId: model.id))
        }
        guard let huggingFaceId = model.huggingFaceId else {
            throw OnDeviceError.modelNotFound(model.displayName)
        }
        return try await MLXHub.loadContainer(
            huggingFaceId: huggingFaceId,
            revision: model.revision ?? "main",
            token: token
        )
    }

    /// Fails early, with a message the user can act on, when the model's weights
    /// clearly cannot fit in the memory iOS still allows this app to use.
    private static func checkMemory(for model: LocalModel) throws {
        guard model.fitsThisDevice else {
            throw OnDeviceError.insufficientMemory(
                model: model.displayName,
                detail: "It needs a device with at least \(model.minimumDeviceMemoryGB) GB of RAM."
            )
        }
        #if os(iOS)
        let available = UInt64(os_proc_available_memory())
        // Weights plus ~15% for activations and the first stretch of KV cache.
        let needed = UInt64(Double(model.downloadBytes) * 1.15)
        if available > 0, needed > available {
            let formatter = ByteCountFormatter()
            formatter.countStyle = .memory
            throw OnDeviceError.insufficientMemory(
                model: model.displayName,
                detail: "It needs about \(formatter.string(fromByteCount: Int64(needed))) but only "
                    + "\(formatter.string(fromByteCount: Int64(available))) is free. "
                    + "Close other apps or pick a smaller model."
            )
        }
        #endif
    }

    /// Splits chat messages into prior turns and the prompt to answer.
    ///
    /// System messages are dropped: the system prompt travels separately as
    /// `ChatRequest.systemPrompt` and becomes the session's instructions.
    static func transcript(
        from messages: [ChatRequest.ChatMessage]
    ) throws -> (history: [ChatRequest.ChatMessage], prompt: String) {
        var turns = messages.filter { $0.role == "user" || $0.role == "assistant" }
        guard let last = turns.last, last.role == "user" else {
            throw OnDeviceError.inferenceError("The conversation has no message to answer.")
        }
        turns.removeLast()
        return (turns, last.content)
    }

    /// Keeps the newest turns that fit `budgetTokens` (estimated from character
    /// counts), together with the prompt and system prompt. Drops whole turns,
    /// oldest first, and never starts the history on an assistant turn.
    static func trimmedHistory(
        _ history: [ChatRequest.ChatMessage],
        prompt: String,
        systemPrompt: String?,
        budgetTokens: Int
    ) -> [ChatRequest.ChatMessage] {
        let fixed = prompt.count + (systemPrompt?.count ?? 0)
        var remaining = max(0, budgetTokens) * charactersPerToken - fixed
        var kept: [ChatRequest.ChatMessage] = []
        for message in history.reversed() {
            remaining -= message.content.count
            guard remaining >= 0 else { break }
            kept.append(message)
        }
        kept.reverse()
        while let first = kept.first, first.role == "assistant" {
            kept.removeFirst()
        }
        return kept
    }

    /// The Foundation Models transcript for earlier turns: instructions, then
    /// user prompts and model responses in order.
    static func foundationTranscript(
        history: [ChatRequest.ChatMessage],
        systemPrompt: String?
    ) -> Transcript {
        var entries: [Transcript.Entry] = []
        if let systemPrompt, !systemPrompt.isEmpty {
            entries.append(.instructions(Transcript.Instructions(
                segments: [.text(Transcript.TextSegment(content: systemPrompt))],
                toolDefinitions: []
            )))
        }
        for message in history {
            let segments: [Transcript.Segment] = [.text(Transcript.TextSegment(content: message.content))]
            if message.role == "assistant" {
                entries.append(.response(Transcript.Response(assetIDs: [], segments: segments)))
            } else {
                entries.append(.prompt(Transcript.Prompt(segments: segments, responseFormat: nil)))
            }
        }
        return Transcript(entries: entries)
    }
}

/// Removes `<think>…</think>` reasoning from streamed text, including tags that
/// arrive split across chunks.
struct ThinkTagFilter {
    private static let openTag = "<think>"
    private static let closeTag = "</think>"

    private var buffer = ""
    private var insideThink = false
    /// Set after `</think>`: drop the blank lines models put before the answer,
    /// which may arrive in later chunks.
    private var trimLeadingNewlines = false

    /// Feeds one streamed chunk and returns the text that is safe to show now.
    mutating func consume(_ chunk: String) -> String {
        buffer += chunk
        var output = ""

        while true {
            let tag = insideThink ? Self.closeTag : Self.openTag
            if let range = buffer.range(of: tag) {
                if !insideThink {
                    output += emit(buffer[..<range.lowerBound])
                }
                buffer.removeSubrange(..<range.upperBound)
                insideThink.toggle()
                if !insideThink {
                    trimLeadingNewlines = true
                }
                continue
            }

            // Hold back a possible partial tag at the end of the buffer.
            let keep = Self.partialTagSuffixLength(buffer, tag: tag)
            let cut = buffer.index(buffer.endIndex, offsetBy: -keep)
            if !insideThink {
                output += emit(buffer[..<cut])
            }
            buffer = String(buffer[cut...])
            return output
        }
    }

    /// Returns whatever is still held back once the stream has ended.
    mutating func finish() -> String {
        defer { buffer = "" }
        return insideThink ? "" : emit(Substring(buffer))
    }

    private mutating func emit(_ text: Substring) -> String {
        guard trimLeadingNewlines else { return String(text) }
        let trimmed = text.drop(while: \.isNewline)
        if !trimmed.isEmpty {
            trimLeadingNewlines = false
        }
        return String(trimmed)
    }

    private static func partialTagSuffixLength(_ text: String, tag: String) -> Int {
        let maxLength = min(text.count, tag.count - 1)
        guard maxLength > 0 else { return 0 }
        for length in stride(from: maxLength, through: 1, by: -1)
        where tag.hasPrefix(text.suffix(length)) {
            return length
        }
        return 0
    }
}

public enum OnDeviceError: LocalizedError {
    case modelNotFound(String)
    case modelNotDownloaded(String)
    case modelLoadFailed
    case formatNotSupported(String)
    case inferenceError(String)
    case insufficientMemory(model: String, detail: String)

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let name):
            return "Model not found: \(name)"
        case .modelNotDownloaded(let name):
            return "Model not downloaded: \(name). Please download it first."
        case .modelLoadFailed:
            return "Failed to load the model"
        case .formatNotSupported(let reason):
            return "Format not supported: \(reason)"
        case .inferenceError(let reason):
            return "Inference error: \(reason)"
        case .insufficientMemory(let model, let detail):
            return "Not enough memory to run \(model). \(detail)"
        }
    }
}

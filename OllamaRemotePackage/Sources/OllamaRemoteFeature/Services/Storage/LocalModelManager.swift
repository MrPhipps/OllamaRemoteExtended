import Foundation
import OnDeviceModelSource
import os

@Observable
@MainActor
public final class LocalModelManager {
    public static let shared = LocalModelManager()

    public private(set) var downloadProgress: [String: Double] = [:]
    public private(set) var downloadingModels: Set<String> = []
    public private(set) var downloadedModels: Set<String> = []
    /// Models the user added from a link in Settings.
    public private(set) var userCatalog = UserModelCatalog()

    /// Built-in models, then the user's, in the order they were added.
    // FCIS: lookups by id across both lists happen in several views; a single
    // catalog value with a lookup function belongs in the pure core.
    public var allModels: [LocalModel] { LocalModel.availableModels + userModels }

    public var userModels: [LocalModel] { userCatalog.models.map(LocalModel.init(userRecord:)) }

    public func model(id: String) -> LocalModel? {
        allModels.first { $0.id == id }
    }

    private let downloadedModelsKey = "downloadedMLXModels"
    private var downloadTasks: [String: Task<Void, Error>] = [:]
    private let logger = Logger(subsystem: "com.ollamaremote.app", category: "LocalModels")

    private init() {
        userCatalog = UserModelStore.load()
        loadDownloadedModels()
        removeLegacyCaches()
    }

    public func isModelDownloaded(_ model: LocalModel) -> Bool {
        downloadedModels.contains(model.id)
    }

    /// Saves a checked model to the user's catalog and returns it, ready to download.
    @discardableResult
    public func addUserModel(_ assessment: ModelAssessment) throws -> LocalModel {
        guard assessment.isRunnable else {
            throw LocalModelError.downloadFailed(assessment.issues.first?.message ?? "This model cannot run here.")
        }
        let record = UserModelRecord(assessment: assessment, addedAt: Date())
        let updated = userCatalog.adding(record)
        try UserModelStore.save(updated)
        userCatalog = updated
        return LocalModel(userRecord: record)
    }

    /// Download an MLX model's files from Hugging Face or the user's HTTPS folder.
    ///
    /// Only fetches files; the model is loaded into memory the first time it is used
    /// in a chat. Throws `CancellationError` when `cancelDownload(for:)` stops it.
    public func downloadModel(_ model: LocalModel) async throws {
        guard model.format == .mlx else {
            throw LocalModelError.unsupportedFormat("Only MLX format models can be downloaded")
        }

        guard model.huggingFaceId != nil || model.directBaseURL != nil else {
            throw LocalModelError.missingHuggingFaceId
        }

        guard !downloadingModels.contains(model.id) else { return }

        downloadingModels.insert(model.id)
        downloadProgress[model.id] = 0
        defer {
            downloadingModels.remove(model.id)
            downloadProgress.removeValue(forKey: model.id)
            downloadTasks.removeValue(forKey: model.id)
        }

        let modelId = model.id
        let report: @Sendable (Double) -> Void = { [weak self] fraction in
            Task { @MainActor in
                self?.downloadProgress[modelId] = fraction
            }
        }
        let huggingFaceId = model.huggingFaceId
        let revision = model.revision ?? ModelReference.defaultRevision
        let directBaseURL = model.directBaseURL
        let token = model.isUserAdded ? await HuggingFaceToken.load() : nil
        let task = Task {
            if let directBaseURL {
                try await DirectModelDownloader.download(modelId: modelId, base: directBaseURL, progress: report)
            } else if let huggingFaceId {
                try await MLXHub.download(huggingFaceId: huggingFaceId, revision: revision, token: token) { progress in
                    report(progress.fractionCompleted)
                }
            }
            // A cancelled download can return without throwing; never record it as done.
            try Task.checkCancellation()
        }
        downloadTasks[model.id] = task
        try await task.value

        downloadedModels.insert(model.id)
        saveDownloadedModels()
    }

    public func cancelDownload(for model: LocalModel) {
        downloadTasks[model.id]?.cancel()
    }

    /// Deletes the model's files. A user-added model is also removed from the list.
    public func deleteModel(_ model: LocalModel) throws {
        downloadedModels.remove(model.id)
        saveDownloadedModels()

        if model.isUserAdded {
            let updated = userCatalog.removing(id: model.id)
            try UserModelStore.save(updated)
            userCatalog = updated
        }

        // A built-in and a user entry can share a Hugging Face repo; keep the files
        // while another entry still uses them.
        if let huggingFaceId = model.huggingFaceId,
           allModels.contains(where: { $0.huggingFaceId == huggingFaceId && downloadedModels.contains($0.id) }) {
            return
        }

        guard let directory = Self.filesDirectory(of: model),
              FileManager.default.fileExists(atPath: directory.path)
        else { return }
        try FileManager.default.removeItem(at: directory)
    }

    /// Bytes the model's files take on disk, or nil when it is not downloaded.
    public func diskUsage(of model: LocalModel) -> Int64? {
        guard downloadedModels.contains(model.id),
              let directory = Self.filesDirectory(of: model)
        else { return nil }
        return Self.allocatedSize(of: directory)
    }

    /// Where the model's files are: the Hub cache, or the user model folder.
    nonisolated static func filesDirectory(of model: LocalModel) -> URL? {
        if model.directBaseURL != nil {
            return UserModelStore.directory(forModelId: model.id)
        }
        return model.huggingFaceId.flatMap(MLXHub.cacheDirectory(for:))
    }

    public func modelSize(_ model: LocalModel) -> String? {
        // Return the estimated size from the model definition
        return model.size
    }

    private func loadDownloadedModels() {
        guard let savedModels = UserDefaults.standard.stringArray(forKey: downloadedModelsKey) else {
            return
        }
        // Keep only models whose files are in the current cache. Ids downloaded by an
        // older build live in the legacy cache, which the current loader cannot read,
        // so they must be downloaded again.
        let models = allModels
        let present = savedModels.filter { id in
            guard let model = models.first(where: { $0.id == id }),
                  let directory = Self.filesDirectory(of: model)
            else { return false }
            return FileManager.default.fileExists(atPath: directory.path)
        }
        downloadedModels = Set(present)
        if present.count != savedModels.count {
            logger.info("Dropped \(savedModels.count - present.count) model(s) missing from the model cache")
            saveDownloadedModels()
        }
    }

    /// Deletes model copies written by mlx-swift-lm 2.x, which the 3.x loader ignores.
    private func removeLegacyCaches() {
        for model in LocalModel.availableModels {
            guard let huggingFaceId = model.huggingFaceId else { continue }
            let legacy = MLXHub.legacyCacheDirectory(for: huggingFaceId)
            guard FileManager.default.fileExists(atPath: legacy.path) else { continue }
            do {
                try FileManager.default.removeItem(at: legacy)
                logger.info("Removed legacy model cache for \(huggingFaceId, privacy: .public)")
            } catch {
                logger.error("Could not remove legacy model cache for \(huggingFaceId, privacy: .public): \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    private func saveDownloadedModels() {
        UserDefaults.standard.set(Array(downloadedModels), forKey: downloadedModelsKey)
    }

    /// Sum of allocated file sizes under `directory`. Hub snapshots are symlinks to
    /// blobs in the same repository directory, so symlinks are skipped to avoid
    /// counting files twice.
    private static func allocatedSize(of directory: URL) -> Int64 {
        let keys: [URLResourceKey] = [.isSymbolicLinkKey, .isRegularFileKey, .totalFileAllocatedSizeKey]
        guard let enumerator = FileManager.default.enumerator(
            at: directory, includingPropertiesForKeys: keys
        ) else { return 0 }

        var total: Int64 = 0
        for case let url as URL in enumerator {
            guard let values = try? url.resourceValues(forKeys: Set(keys)),
                  values.isSymbolicLink != true,
                  values.isRegularFile == true
            else { continue }
            total += Int64(values.totalFileAllocatedSize ?? 0)
        }
        return total
    }
}

public enum LocalModelError: LocalizedError {
    case unsupportedFormat(String)
    case missingHuggingFaceId
    case downloadFailed(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedFormat(let reason):
            return "Unsupported format: \(reason)"
        case .missingHuggingFaceId:
            return "Model is missing HuggingFace ID"
        case .downloadFailed(let reason):
            return "Download failed: \(reason)"
        }
    }
}

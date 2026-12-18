import Foundation
import OnDeviceModelSource
import os

/// Reads and writes the user's added models, and owns the folder their files go in.
///
/// `Library/Application Support/OnDeviceModels/` holds `catalog.json` and, for
/// models added from a plain HTTPS folder, one folder of files per model.
/// Hugging Face models stay in the Hub cache, like the built-in ones.
enum UserModelStore {
    private static let logger = Logger(subsystem: "com.ollamaremote.app", category: "UserModels")

    static var rootDirectory: URL {
        URL.applicationSupportDirectory.appending(path: "OnDeviceModels", directoryHint: .isDirectory)
    }

    static var catalogURL: URL { rootDirectory.appending(path: "catalog.json") }

    /// Where a direct-URL model's files live once downloaded.
    static func directory(forModelId id: String) -> URL {
        rootDirectory.appending(path: id, directoryHint: .isDirectory)
    }

    /// The saved catalog, or an empty one when there is none or it cannot be read.
    static func load() -> UserModelCatalog {
        guard let data = try? Data(contentsOf: catalogURL) else { return UserModelCatalog() }
        do {
            return try UserModelCatalog.decoded(from: data)
        } catch {
            logger.error("Could not read the user model catalog: \(String(describing: error), privacy: .public)")
            return UserModelCatalog()
        }
    }

    static func save(_ catalog: UserModelCatalog) throws {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        var url = catalogURL
        try catalog.encoded().write(to: url, options: .atomic)
        // The catalog is small and rebuildable; keep model files out of iCloud backups.
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var root = rootDirectory
        try? root.setResourceValues(values)
        try? url.setResourceValues(values)
    }
}

/// The user's Hugging Face access token, kept in the Keychain.
enum HuggingFaceToken {
    static let keychainKey = "huggingFaceAccessToken"

    static func load() async -> String? {
        let token = try? await KeychainService.shared.retrieve(key: keychainKey)
        guard let token, !token.isEmpty else { return nil }
        return token
    }

    static func save(_ token: String) async throws {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            try await KeychainService.shared.delete(key: keychainKey)
        } else {
            try await KeychainService.shared.store(key: keychainKey, value: trimmed)
        }
    }

    static func delete() async throws {
        try await KeychainService.shared.delete(key: keychainKey)
    }
}

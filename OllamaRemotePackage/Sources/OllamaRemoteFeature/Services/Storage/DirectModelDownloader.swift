import Foundation
import OnDeviceModelSource

/// Downloads a model from a plain HTTPS folder into its own folder on disk.
///
/// Files go to a `.partial` folder first, which is renamed only when every
/// file has arrived, so a cancelled or failed download never looks complete.
enum DirectModelDownloader {
    static func download(
        modelId: String,
        base: URL,
        progress: @Sendable @escaping (Double) -> Void
    ) async throws {
        let manifest = try await DirectModelFiles.resolve(base: base)
        let destination = UserModelStore.directory(forModelId: modelId)
        let partial = destination.appendingPathExtension("partial")
        let fileManager = FileManager.default

        try? fileManager.removeItem(at: partial)
        try fileManager.createDirectory(at: partial, withIntermediateDirectories: true)

        do {
            let totalBytes = max(manifest.files.reduce(Int64(0)) { $0 + ($1.size ?? 0) }, 1)
            var doneBytes: Int64 = 0
            progress(0)

            for file in manifest.files {
                try Task.checkCancellation()
                // Names come from DirectModelManifest or a checked shard index.
                guard DirectModelManifest.isSafeFileName(file.path) else {
                    throw LocalModelError.downloadFailed("Unsafe file name: \(file.path)")
                }
                let (temporary, response) = try await URLSession.shared.download(from: base.appending(path: file.path))
                guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                    throw LocalModelError.downloadFailed("\(file.path) could not be downloaded.")
                }
                try fileManager.moveItem(at: temporary, to: partial.appending(path: file.path))
                doneBytes += file.size ?? 0
                progress(Double(doneBytes) / Double(totalBytes))
            }

            try? fileManager.removeItem(at: destination)
            try fileManager.moveItem(at: partial, to: destination)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            var excluded = destination
            try? excluded.setResourceValues(values)
            progress(1)
        } catch {
            try? fileManager.removeItem(at: partial)
            throw error
        }
    }
}

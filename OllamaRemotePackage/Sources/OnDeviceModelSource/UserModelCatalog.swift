import Foundation

/// A model the user added from Settings, as saved on disk.
public struct UserModelRecord: Codable, Hashable, Sendable, Identifiable {
    /// Stable id, prefixed `user-` so it never collides with a built-in model.
    public let id: String
    public let reference: ModelReference
    public var displayName: String
    public let parameterLabel: String?
    public let modelType: String?
    public let quantizationBits: Int?
    public let contextLength: Int?
    public let downloadBytes: Int64
    public let minimumDeviceMemoryGB: Int
    public let addedAt: Date

    public init(
        id: String,
        reference: ModelReference,
        displayName: String,
        parameterLabel: String?,
        modelType: String?,
        quantizationBits: Int?,
        contextLength: Int?,
        downloadBytes: Int64,
        minimumDeviceMemoryGB: Int,
        addedAt: Date
    ) {
        self.id = id
        self.reference = reference
        self.displayName = displayName
        self.parameterLabel = parameterLabel
        self.modelType = modelType
        self.quantizationBits = quantizationBits
        self.contextLength = contextLength
        self.downloadBytes = downloadBytes
        self.minimumDeviceMemoryGB = minimumDeviceMemoryGB
        self.addedAt = addedAt
    }

    /// The record for a runnable assessment.
    public init(assessment: ModelAssessment, addedAt: Date) {
        self.init(
            id: Self.id(for: assessment.reference),
            reference: assessment.reference,
            displayName: assessment.displayName,
            parameterLabel: assessment.parameterLabel,
            modelType: assessment.modelType,
            quantizationBits: assessment.quantizationBits,
            contextLength: assessment.contextLength,
            downloadBytes: assessment.downloadBytes,
            minimumDeviceMemoryGB: assessment.minimumDeviceMemoryGB,
            addedAt: addedAt
        )
    }

    /// The same reference always gets the same id, so adding it twice replaces it.
    public static func id(for reference: ModelReference) -> String {
        switch reference {
        case .huggingFace(let repo, let revision):
            let base = "user-hf-\(repo.owner)--\(repo.name)"
            return revision == ModelReference.defaultRevision ? base : base + "@" + revision
        case .directURL(let url):
            return "user-url-" + String(fnv1a64(url.absoluteString), radix: 16)
        }
    }

    /// FNV-1a: small, stable across launches and platforms (unlike `hashValue`).
    static func fnv1a64(_ text: String) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x0000_0100_0000_01b3
        }
        return hash
    }
}

/// The user's added models, in the order they were added.
public struct UserModelCatalog: Codable, Hashable, Sendable {
    /// Bumped when the saved format changes.
    public static let currentVersion = 1

    public private(set) var version: Int
    public private(set) var models: [UserModelRecord]

    public init(models: [UserModelRecord] = []) {
        self.version = Self.currentVersion
        self.models = models
    }

    /// Adds a record, replacing any with the same id in place.
    public func adding(_ record: UserModelRecord) -> UserModelCatalog {
        var copy = self
        if let index = copy.models.firstIndex(where: { $0.id == record.id }) {
            copy.models[index] = record
        } else {
            copy.models.append(record)
        }
        return copy
    }

    public func removing(id: String) -> UserModelCatalog {
        var copy = self
        copy.models.removeAll { $0.id == id }
        return copy
    }

    public func record(id: String) -> UserModelRecord? {
        models.first { $0.id == id }
    }

    public func encoded() throws(UserModelCatalogError) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        do {
            return try encoder.encode(self)
        } catch {
            throw .encodingFailed
        }
    }

    public static func decoded(from data: Data) throws(UserModelCatalogError) -> UserModelCatalog {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let catalog: UserModelCatalog
        do {
            catalog = try decoder.decode(UserModelCatalog.self, from: data)
        } catch {
            throw .unreadable
        }
        guard catalog.version <= currentVersion else { throw .newerVersion(catalog.version) }
        return catalog
    }
}

public enum UserModelCatalogError: Error, Equatable, Sendable {
    case encodingFailed
    case unreadable
    /// Written by a newer app version; left untouched rather than overwritten.
    case newerVersion(Int)
}

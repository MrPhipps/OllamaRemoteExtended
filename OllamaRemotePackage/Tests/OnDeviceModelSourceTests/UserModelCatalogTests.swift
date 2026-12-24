import Foundation
import Testing
@testable import OnDeviceModelSource

@Suite("User model catalog")
struct UserModelCatalogTests {

    private func record(_ id: String = "user-hf-a--b", name: String = "b") throws -> UserModelRecord {
        UserModelRecord(
            id: id,
            reference: .huggingFace(repo: Fixture.repo("a/b"), revision: "main"),
            displayName: name,
            parameterLabel: "1B",
            modelType: "qwen3",
            quantizationBits: 4,
            contextLength: 32_768,
            downloadBytes: 600_000_000,
            minimumDeviceMemoryGB: 4,
            addedAt: Date(timeIntervalSince1970: 1_800_000_000)
        )
    }

    @Test("Ids are stable and prefixed so they never match a built-in model")
    func ids() throws {
        let main = ModelReference.huggingFace(repo: Fixture.repo("mlx-community/Qwen3-1.7B-4bit"), revision: "main")
        #expect(UserModelRecord.id(for: main) == "user-hf-mlx-community--Qwen3-1.7B-4bit")

        let pinned = ModelReference.huggingFace(repo: Fixture.repo("mlx-community/Qwen3-1.7B-4bit"), revision: "v2")
        #expect(UserModelRecord.id(for: pinned) == "user-hf-mlx-community--Qwen3-1.7B-4bit@v2")

        let url = ModelReference.directURL(try #require(URL(string: "https://example.com/m")))
        #expect(UserModelRecord.id(for: url) == UserModelRecord.id(for: url))
        #expect(UserModelRecord.id(for: url).hasPrefix("user-url-"))
    }

    @Test("FNV-1a matches the published test vectors")
    func fnv() {
        #expect(UserModelRecord.fnv1a64("") == 0xcbf2_9ce4_8422_2325)
        #expect(UserModelRecord.fnv1a64("a") == 0xaf63_dc4c_8601_ec8c)
    }

    @Test("Adding the same id replaces it in place")
    func addReplaces() throws {
        let catalog = UserModelCatalog()
            .adding(try record("user-1", name: "one"))
            .adding(try record("user-2", name: "two"))
            .adding(try record("user-1", name: "one again"))
        #expect(catalog.models.map(\.id) == ["user-1", "user-2"])
        #expect(catalog.record(id: "user-1")?.displayName == "one again")
    }

    @Test("Removing drops only that id")
    func remove() throws {
        let catalog = UserModelCatalog(models: [try record("user-1"), try record("user-2")]).removing(id: "user-1")
        #expect(catalog.models.map(\.id) == ["user-2"])
    }

    @Test("Catalog survives encoding and decoding")
    func roundTrip() throws {
        let catalog = UserModelCatalog(models: [try record()])
        #expect(try UserModelCatalog.decoded(from: catalog.encoded()) == catalog)
    }

    @Test("A catalog from a newer app version is not read")
    func newerVersion() {
        let json = Data(#"{"version": 99, "models": []}"#.utf8)
        #expect(throws: UserModelCatalogError.newerVersion(99)) { try UserModelCatalog.decoded(from: json) }
        #expect(throws: UserModelCatalogError.unreadable) { try UserModelCatalog.decoded(from: Data("x".utf8)) }
    }

    @Test("A record built from an assessment carries its facts")
    func fromAssessment() throws {
        let info = try Fixture.info(Fixture.qwenInfo)
        let assessment = ModelAssessor.assess(AssessmentInput(
            reference: try ModelReference.parse(info.id),
            files: info.files,
            config: try ModelConfigSummary(configJSON: Fixture.qwenConfig),
            architecture: .supported,
            physicalMemoryBytes: Fixture.iPhone18ProMemory
        ))
        let record = UserModelRecord(assessment: assessment, addedAt: Date(timeIntervalSince1970: 0))
        #expect(record.id == "user-hf-mlx-community--Qwen3-1.7B-4bit")
        #expect(record.quantizationBits == 4)
        #expect(record.downloadBytes == assessment.downloadBytes)
    }
}

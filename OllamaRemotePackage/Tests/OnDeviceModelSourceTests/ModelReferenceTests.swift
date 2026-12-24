import Foundation
import Testing
@testable import OnDeviceModelSource

@Suite("Model reference parsing")
struct ModelReferenceTests {

    @Test("Hugging Face forms all read as the same repository", arguments: [
        "mlx-community/Qwen3-1.7B-4bit",
        "  mlx-community/Qwen3-1.7B-4bit\n",
        "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit",
        "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/",
        "https://www.huggingface.co/mlx-community/Qwen3-1.7B-4bit",
        "huggingface.co/mlx-community/Qwen3-1.7B-4bit",
        "hf.co/mlx-community/Qwen3-1.7B-4bit",
        "https://hf.co/mlx-community/Qwen3-1.7B-4bit",
        "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/tree/main",
        "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/blob/main/config.json",
        "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit?library=mlx",
    ])
    func huggingFaceForms(input: String) throws {
        let reference = try ModelReference.parse(input)
        #expect(reference == .huggingFace(repo: Fixture.repo("mlx-community/Qwen3-1.7B-4bit"), revision: "main"))
    }

    @Test("A revision in the link is kept")
    func revision() throws {
        let reference = try ModelReference.parse(
            "https://huggingface.co/prism-ml/Bonsai-8B-mlx-1bit/resolve/3b1b1768/config.json")
        #expect(reference == .huggingFace(repo: Fixture.repo("prism-ml/Bonsai-8B-mlx-1bit"), revision: "3b1b1768"))
        #expect(reference.webURL.absoluteString == "https://huggingface.co/prism-ml/Bonsai-8B-mlx-1bit/tree/3b1b1768")
    }

    @Test("Other HTTPS links are direct folders; a file link means its folder")
    func directURL() throws {
        let folder = try ModelReference.parse("https://models.example.com/qwen3-1.7b-4bit/")
        #expect(folder == .directURL(try #require(URL(string: "https://models.example.com/qwen3-1.7b-4bit"))))

        let file = try ModelReference.parse("https://models.example.com/qwen3-1.7b-4bit/config.json?x=1")
        #expect(file == folder)
        #expect(folder.sourceName == "models.example.com")

        let sharded = try ModelReference.parse(
            "https://models.example.com/qwen3-1.7b-4bit/model.safetensors.index.json")
        #expect(sharded == folder)
    }

    @Test("Rejected inputs give the matching error", arguments: [
        ("", ModelReferenceError.empty),
        ("   ", .empty),
        ("http://models.example.com/qwen", .notHTTPS("http://models.example.com/qwen")),
        ("qwen3", .invalidRepositoryID("qwen3")),
        ("a/b/c", .invalidRepositoryID("a/b/c")),
        ("-bad/name", .invalidRepositoryID("-bad/name")),
        ("owner/na me", .invalidRepositoryID("owner/na me")),
        ("owner/..", .invalidRepositoryID("owner/..")),
        ("https://huggingface.co/datasets/squad/plain", .notAModelRepository("https://huggingface.co/datasets/squad/plain")),
        ("https://huggingface.co/spaces/a/b", .notAModelRepository("https://huggingface.co/spaces/a/b")),
        ("https://huggingface.co/models?search=qwen", .unrecognized("https://huggingface.co/models?search=qwen")),
        ("https://huggingface.co/mlx-community", .unrecognized("https://huggingface.co/mlx-community")),
        ("https://ollama.com/library/qwen3:8b", .ollamaLibrary("qwen3:8b")),
        ("ollama.com/library/llama3.2", .ollamaLibrary("llama3.2")),
        ("ftp://example.com/model", .notHTTPS("ftp://example.com/model")),
    ] as [(String, ModelReferenceError)])
    func rejected(input: String, expected: ModelReferenceError) {
        #expect(throws: expected) { try ModelReference.parse(input) }
    }

    @Test("Every error has a message for the user")
    func messages() {
        let errors: [ModelReferenceError] = [
            .empty, .notHTTPS("x"), .unrecognized("x"), .invalidRepositoryID("x"),
            .invalidRevision("x"), .notAModelRepository("x"), .ollamaLibrary("x"),
        ]
        for error in errors {
            #expect(!error.message.isEmpty)
        }
    }

    @Test("A reference survives saving and loading")
    func codableRoundTrip() throws {
        let references: [ModelReference] = [
            .huggingFace(repo: Fixture.repo("mlx-community/Qwen3-1.7B-4bit"), revision: "main"),
            .directURL(try #require(URL(string: "https://models.example.com/m"))),
        ]
        let data = try JSONEncoder().encode(references)
        #expect(try JSONDecoder().decode([ModelReference].self, from: data) == references)
    }

    @Test("A saved repository id that is invalid fails to load")
    func invalidSavedRepository() {
        let json = Data(#"{"huggingFace":{"repo":"not valid","revision":"main"}}"#.utf8)
        #expect(throws: DecodingError.self) { try JSONDecoder().decode(ModelReference.self, from: json) }
    }
}

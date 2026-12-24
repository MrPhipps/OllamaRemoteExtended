import Foundation
import Testing
@testable import OnDeviceModelSource

@Suite("Repository metadata")
struct RepositoryMetadataTests {

    @Test("Reads the fields the app uses from the Hub API")
    func decodesInfo() throws {
        let info = try Fixture.info(Fixture.qwenInfo)
        #expect(info.id == "mlx-community/Qwen3-1.7B-4bit")
        #expect(info.gated == .open)
        #expect(info.libraryName == "mlx")
        #expect(info.files.count == 11)
        #expect(info.files.first { $0.path == "model.safetensors" }?.size == 968_950_000)
    }

    @Test("A chat template is found in the tokenizer config or as a file")
    func chatTemplate() throws {
        #expect(try Fixture.info(Fixture.qwenInfo).hasChatTemplate)
        #expect(try !Fixture.info(Fixture.ggufInfo).hasChatTemplate)
        let file = Data(#"{"id":"a/b","siblings":[{"rfilename":"chat_template.jinja","size":10}]}"#.utf8)
        #expect(try Fixture.info(file).hasChatTemplate)

        #expect(TokenizerConfigFacts.hasChatTemplate(Data(#"{"chat_template": "x"}"#.utf8)))
        #expect(TokenizerConfigFacts.hasChatTemplate(Data(#"{"chat_template": [{"name": "default", "template": "x"}]}"#.utf8)))
        #expect(!TokenizerConfigFacts.hasChatTemplate(Data(#"{"chat_template": null}"#.utf8)))
        #expect(!TokenizerConfigFacts.hasChatTemplate(Data(#"{"eos_token": "x"}"#.utf8)))
    }

    @Test("Gated values map to access kinds")
    func gated() throws {
        #expect(try Fixture.info(Fixture.gatedLlamaInfo).gated == .manual)
        let auto = Data(#"{"id":"a/b","gated":"auto","siblings":[]}"#.utf8)
        #expect(try Fixture.info(auto).gated == .automatic)
        let missing = Data(#"{"id":"a/b"}"#.utf8)
        #expect(try Fixture.info(missing).gated == .open)
    }

    @Test("Reads model type, bits and context from config.json")
    func config() throws {
        let qwen = try ModelConfigSummary(configJSON: Fixture.qwenConfig)
        let fourBit = QuantizationScheme(mode: .affine, bits: 4, groupSize: 64)
        #expect(qwen == ModelConfigSummary(
            modelType: "qwen3", weightFormat: .mlx(MLXQuantization(scheme: fourBit)), contextLength: 40_960
        ))
        #expect(qwen.quantizationBits == 4)

        let llama = try ModelConfigSummary(configJSON: Fixture.llamaConfig)
        #expect(llama.quantizationBits == nil)

        let gemma = try ModelConfigSummary(configJSON: Fixture.gemmaVisionConfig)
        #expect(gemma.modelType == "gemma3")
        #expect(gemma.contextLength == 131_072)
    }

    @Test("A GPTQ checkpoint is quantized for another runtime, not MLX")
    func gptqConfig() throws {
        let gptq = try ModelConfigSummary(configJSON: Fixture.gptqConfig)
        #expect(gptq.weightFormat == .otherRuntime(method: "gptq"))
        #expect(gptq.quantizationBits == nil)
    }

    @Test("Per-layer MLX settings are read; layers set to false are skipped")
    func perLayerConfig() throws {
        let config = try ModelConfigSummary(configJSON: Fixture.mixedPrecisionConfig)
        let expected = MLXQuantization(
            scheme: QuantizationScheme(mode: .affine, bits: 4, groupSize: 64),
            layerSchemes: ["lm_head": QuantizationScheme(mode: .affine, bits: 8, groupSize: 64)]
        )
        #expect(config.weightFormat == .mlx(expected))
        #expect(expected.unsupportedReason == nil)
    }

    @Test(
        "MLX quantization limits match mlx 0.33",
        arguments: [
            (QuantizationScheme(mode: .affine, bits: 1, groupSize: 128), true),
            (QuantizationScheme(mode: .affine, bits: 3, groupSize: 32), true),
            (QuantizationScheme(mode: .affine, bits: 8, groupSize: 64), true),
            (QuantizationScheme(mode: .affine, bits: 7, groupSize: 64), false),
            (QuantizationScheme(mode: .affine, bits: 16, groupSize: 64), false),
            (QuantizationScheme(mode: .affine, bits: 4, groupSize: 256), false),
            (QuantizationScheme(mode: .mxfp4, bits: 4, groupSize: 32), true),
            (QuantizationScheme(mode: .mxfp4, bits: 4, groupSize: 64), false),
            (QuantizationScheme(mode: .mxfp8, bits: 8, groupSize: 32), true),
            (QuantizationScheme(mode: .mxfp8, bits: 4, groupSize: 32), false),
            (QuantizationScheme(mode: .nvfp4, bits: 4, groupSize: 16), true),
            (QuantizationScheme(mode: .nvfp4, bits: 4, groupSize: 32), false),
        ]
    )
    func quantizationLimits(scheme: QuantizationScheme, supported: Bool) {
        #expect((scheme.unsupportedReason == nil) == supported)
    }

    @Test(
        "A quantization block MLX cannot decode is unreadable",
        arguments: [
            #"{"quantization": {"bits": 4}}"#,
            #"{"quantization": {"group_size": 64}}"#,
            #"{"quantization": {"bits": 4, "group_size": 64, "mode": "int4"}}"#,
            #"{"quantization": {"bits": 4, "group_size": 64, "lm_head": {"bits": 8}}}"#,
            #"{"quantization": "4bit"}"#,
        ]
    )
    func unreadableQuantization(json: String) throws {
        let config = try ModelConfigSummary(configJSON: Data(json.utf8))
        guard case .unreadable = config.weightFormat else {
            Issue.record("expected unreadable, got \(config.weightFormat)")
            return
        }
    }

    @Test("A config that is not a JSON object is rejected")
    func badConfig() {
        #expect(throws: ModelMetadataError.invalidConfig) { try ModelConfigSummary(configJSON: Data("[1]".utf8)) }
        #expect(throws: ModelMetadataError.invalidConfig) { try ModelConfigSummary(configJSON: Data("nope".utf8)) }
    }

    @Test("Shard names come from the index, unique and sorted")
    func shards() throws {
        #expect(try DirectModelManifest.shardNames(fromIndex: Fixture.shardIndex) == [
            "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        ])
    }

    @Test("A shard name that escapes the folder is refused")
    func pathTraversal() {
        #expect(throws: ModelMetadataError.invalidSafetensorsIndex) {
            try DirectModelManifest.shardNames(fromIndex: Fixture.maliciousShardIndex)
        }
        #expect(!DirectModelManifest.isSafeFileName(".hidden"))
        #expect(!DirectModelManifest.isSafeFileName("a\\b"))
        #expect(DirectModelManifest.isSafeFileName("model.safetensors"))
    }

    @Test("API and file URLs are built from the repository and revision")
    func urls() {
        let repo = Fixture.repo("mlx-community/Qwen3-1.7B-4bit")
        #expect(HuggingFaceModelInfo.apiURL(repo: repo, revision: "main")?.absoluteString
            == "https://huggingface.co/api/models/mlx-community/Qwen3-1.7B-4bit/revision/main?blobs=true")
        #expect(HuggingFaceModelInfo.fileURL(repo: repo, revision: "main", path: "config.json")?.absoluteString
            == "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/main/config.json")
    }
}

@Suite("Model assessment")
struct ModelAssessmentTests {

    private func input(
        _ infoData: Data,
        config: Data?,
        architecture: ArchitectureSupport = .supported,
        hasToken: Bool = false,
        memory: UInt64 = Fixture.iPhone18ProMemory
    ) throws -> AssessmentInput {
        let info = try Fixture.info(infoData)
        return AssessmentInput(
            reference: try ModelReference.parse(info.id),
            files: info.files,
            config: try config.map { try ModelConfigSummary(configJSON: $0) },
            architecture: architecture,
            gated: info.gated,
            isDisabled: info.isDisabled,
            hasToken: hasToken,
            tags: info.tags,
            physicalMemoryBytes: memory
        )
    }

    @Test("An MLX 4-bit repository is runnable on an iPhone 18 Pro")
    func runnable() throws {
        let assessment = ModelAssessor.assess(try input(Fixture.qwenInfo, config: Fixture.qwenConfig))
        #expect(assessment.isRunnable)
        #expect(assessment.issues.isEmpty)
        #expect(assessment.notes.isEmpty)
        #expect(assessment.displayName == "Qwen3-1.7B-4bit")
        #expect(assessment.parameterLabel == "1.7B")
        #expect(assessment.quantizationLabel == "4-bit")
        #expect(assessment.contextLength == 40_960)
        #expect(assessment.minimumDeviceMemoryGB == 4)
        // Every top-level .safetensors and .json file (vocab.json too); not README or merges.txt.
        #expect(assessment.downloadBytes == 968_950_000 + 707 + 937 + 49_112 + 613 + 11_422_654 + 9_732 + 2_776_833)
    }

    @Test("GPTQ weights are refused before download")
    func gptqRefused() throws {
        let assessment = ModelAssessor.assess(try input(Fixture.qwenInfo, config: Fixture.gptqConfig))
        #expect(!assessment.isRunnable)
        #expect(assessment.issues == [.otherRuntimeQuantization(method: "gptq")])
        #expect(assessment.quantizationLabel == "GPTQ")
        #expect(!assessment.notes.contains(.notQuantized))
    }

    @Test("7-bit MLX weights are refused; MXFP4 weights are labelled")
    func quantizationModes() throws {
        let sevenBit = Data(#"{"model_type": "qwen3", "quantization": {"bits": 7, "group_size": 64}}"#.utf8)
        let refused = ModelAssessor.assess(try input(Fixture.qwenInfo, config: sevenBit))
        #expect(!refused.isRunnable)
        guard case .unsupportedQuantization = refused.issues.first else {
            Issue.record("expected unsupportedQuantization, got \(refused.issues)")
            return
        }

        let mxfp4 = Data(#"{"model_type": "qwen3", "quantization": {"bits": 4, "group_size": 32, "mode": "mxfp4"}}"#.utf8)
        let runnable = ModelAssessor.assess(try input(Fixture.qwenInfo, config: mxfp4))
        #expect(runnable.isRunnable)
        #expect(runnable.quantizationLabel == "4-bit MXFP4")
    }

    @Test("A GGUF-only repository is refused with the Ollama-format reason")
    func gguf() throws {
        let assessment = ModelAssessor.assess(try input(Fixture.ggufInfo, config: nil))
        #expect(!assessment.isRunnable)
        #expect(assessment.issues.contains(.ggufOnly))
        #expect(assessment.issues.contains(.missingConfig))
    }

    @Test("A gated repository needs a token; with one it only gets a note")
    func gatedToken() throws {
        let without = ModelAssessor.assess(try input(Fixture.gatedLlamaInfo, config: Fixture.llamaConfig))
        #expect(without.issues == [.gatedNeedsToken])
        #expect(without.notes.contains(.notQuantized))

        let with = ModelAssessor.assess(try input(Fixture.gatedLlamaInfo, config: Fixture.llamaConfig, hasToken: true))
        #expect(with.isRunnable)
        #expect(with.notes.contains(.usesSavedToken))
        // Files under original/ are not downloaded, so not counted.
        #expect(with.downloadBytes < 2_600_000_000)
    }

    @Test("An architecture MLX does not implement is refused")
    func unsupported() throws {
        let assessment = ModelAssessor.assess(
            try input(Fixture.qwenInfo, config: Fixture.qwenConfig, architecture: .unsupported))
        #expect(assessment.issues == [.unsupportedArchitecture("qwen3")])
    }

    @Test("A config with no model_type is refused")
    func noModelType() throws {
        let assessment = ModelAssessor.assess(try input(Fixture.qwenInfo, config: Data("{}".utf8)))
        #expect(assessment.issues == [.missingModelType])
    }

    @Test("A model too large for the device is refused with the sizes")
    func tooLarge() throws {
        let big = Data("""
        {"id": "mlx-community/gemma-3-27b-it-4bit", "siblings": [
          {"rfilename": "config.json", "size": 1000},
          {"rfilename": "tokenizer.json", "size": 1000},
          {"rfilename": "model.safetensors", "size": 16000000000}]}
        """.utf8)
        let assessment = ModelAssessor.assess(try input(big, config: Fixture.qwenConfig))
        guard case .tooLargeForDevice(let required, let device)? = assessment.issues.first else {
            Issue.record("expected tooLargeForDevice, got \(assessment.issues)")
            return
        }
        #expect(required > 16_000_000_000)
        #expect(device == Fixture.iPhone18ProMemory)
        // Beyond the 32 GB tier: (16 GB × 1.15 + 0.5 GB) / 0.63 / 0.93 = 32.3, rounded up.
        #expect(assessment.minimumDeviceMemoryGB == 33)
    }

    @Test("Every issue and note has a message")
    func messages() {
        let issues: [ModelIssue] = [
            .ggufOnly, .noSafetensorsWeights, .missingConfig, .missingTokenizer, .missingModelType,
            .unsupportedArchitecture("x"), .gatedNeedsToken, .disabled,
            .tooLargeForDevice(requiredBytes: 1, deviceMemoryBytes: 1),
        ]
        let notes: [ModelNote] = [.notQuantized, .noChatTemplate, .usesSavedToken, .sizeIncomplete, .visionModel]
        #expect(issues.allSatisfy { !$0.message.isEmpty })
        #expect(notes.allSatisfy { !$0.message.isEmpty })
    }

    @Test("Parameter labels are read from model names", arguments: [
        ("Qwen3-1.7B-4bit", "1.7B"),
        ("SmolLM2-360M-Instruct-4bit", "360M"),
        ("gemma-3-27b-it-qat-4bit", "27B"),
        ("Bonsai-8B-mlx-1bit", "8B"),
        ("Llama-3.2-1B-Instruct", "1B"),
        ("model-4bit", nil),
        ("Mistral-7B-v0.3", "7B"),
    ] as [(String, String?)])
    func parameterLabels(name: String, expected: String?) {
        #expect(ModelAssessor.parameterLabel(in: name) == expected)
    }
}

@Suite("Memory estimate")
struct MemoryEstimateTests {
    private static let megabyte: Int64 = 1_000_000

    /// The rule reproduces the minimum RAM chosen by hand for the built-in catalog.
    @Test("Matches the built-in catalog", arguments: [
        (290, 4), (640, 4), (1_300, 4), (1_950, 6), (2_500, 6), (3_610, 8), (5_160, 12), (7_000, 16),
    ])
    func catalog(weightsMB: Int, expectedGB: Int) {
        #expect(MemoryEstimate(weightBytes: Int64(weightsMB) * Self.megabyte).minimumDeviceMemoryGB == expectedGB)
    }

    @Test("Beyond the largest tier the estimate never drops below it")
    func beyondTiers() {
        let estimate = MemoryEstimate(weightBytes: 30_000 * Self.megabyte)
        #expect(estimate.minimumDeviceMemoryGB > 32)
    }

    @Test("A model that fits its tier's reported memory fits the device")
    func fits() {
        let estimate = MemoryEstimate(weightBytes: 3_610 * Self.megabyte)
        #expect(estimate.fits(physicalMemoryBytes: Fixture.iPhone8GBMemory))
        #expect(!estimate.fits(physicalMemoryBytes: 5_580_000_000))
    }
}

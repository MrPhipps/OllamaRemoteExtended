// swift-tools-version: 6.2
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

// Warnings are errors in every target of this package (SE-0443). This covers
// only our own code: dependencies' warnings stay warnings.
let strictWarnings: [SwiftSetting] = [.treatAllWarnings(as: .error)]

let package = Package(
    name: "OllamaRemoteFeature",
    // iOS 27: on-device chat uses Foundation Models' LanguageModelSession through
    // mlx-swift-lm's MLXFoundationModels bridge (needs the iOS 27 SDK / Xcode 27).
    platforms: [.iOS("27.0")],
    products: [
        // Products define the executables and libraries a package produces, making them visible to other packages.
        .library(
            name: "OllamaRemoteFeature",
            targets: ["OllamaRemoteFeature"]
        ),
        .library(
            name: "OnDeviceModelSource",
            targets: ["OnDeviceModelSource"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/LiYanan2004/MarkdownView.git", from: "3.0.0"),
        // 3.33 brings 1-bit affine quantization (mlx core) and ternary Qwen 3.5
        // checkpoints (prism_hadamard_qwen35), needed for the Bonsai models.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.33.0")),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        // Targets are the basic building blocks of a package, defining a module or a test suite.
        // Targets can depend on other targets in this package and products from dependencies.

        // Foundation-only rules for adding on-device models: parsing links, reading
        // repository metadata, deciding if a model fits. No SwiftUI or MLX, so it
        // builds, tests and generates DocC on Linux as well as on Apple platforms.
        .target(
            name: "OnDeviceModelSource",
            swiftSettings: strictWarnings
        ),
        .testTarget(
            name: "OnDeviceModelSourceTests",
            dependencies: ["OnDeviceModelSource"],
            swiftSettings: strictWarnings
        ),
        .target(
            name: "OllamaRemoteFeature",
            dependencies: [
                "OnDeviceModelSource",
                .product(name: "MarkdownView", package: "MarkdownView"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXFoundationModels", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            swiftSettings: strictWarnings
        ),
        .testTarget(
            name: "OllamaRemoteFeatureTests",
            dependencies: [
                "OllamaRemoteFeature"
            ],
            swiftSettings: strictWarnings
        ),
    ]
)

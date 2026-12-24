#!/usr/bin/env bash
# Type-checks the app's non-UI on-device model files on Linux (no Xcode, no Metal),
# against small stand-ins for os.Logger, Security/Keychain and MLX.
# It catches Swift type and concurrency errors; it does not replace an Xcode build.
# Checked files are symlinked, so this always checks the current sources.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/OllamaRemotePackage/Sources"
H="${SHELL_CHECK_DIR:-$ROOT/.build/shell-check}"
FILES=(
    Models/LLM/LocalModel.swift
    Services/Storage/LocalModelManager.swift
    Services/Storage/UserModelStore.swift
    Services/Storage/ModelInspector.swift
    Services/Storage/DirectModelDownloader.swift
)

rm -rf "$H"
mkdir -p "$H/Sources/Shell" "$H/Sources/os" "$H/Sources/MLXLLM"
for f in "${FILES[@]}"; do ln -s "$SRC/OllamaRemoteFeature/$f" "$H/Sources/Shell/$(basename "$f")"; done
ln -s "$SRC/OnDeviceModelSource" "$H/Sources/OnDeviceModelSource"

cat > "$H/Package.swift" <<'SWIFT'
// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "ShellCheck", targets: [
  .target(name: "OnDeviceModelSource", exclude: ["OnDeviceModelSource.docc"]),
  .target(name: "os"), .target(name: "MLXLLM"),
  .target(name: "Shell", dependencies: ["OnDeviceModelSource", "os", "MLXLLM"]),
])
SWIFT

cat > "$H/Sources/os/Logger.swift" <<'SWIFT'
// Stand-in for Apple's os.Logger so shell files type-check on Linux.
// The compiler looks this up in any module named "os"; defining it keeps the build warning-free.
public let osLogStringSectionName = "__TEXT,__oslogstring,cstring_literals"
public struct Logger: Sendable {
    public init(subsystem: String, category: String) {}
    public func info(_ message: LogMessage) {}
    public func error(_ message: LogMessage) {}
}
public enum LogPrivacy: Sendable { case `public`, `private` }
public struct LogMessage: ExpressibleByStringInterpolation, Sendable {
    public init(stringLiteral value: String) {}
    public init(stringInterpolation: Interpolation) {}
    public struct Interpolation: StringInterpolationProtocol {
        public init(literalCapacity: Int, interpolationCount: Int) {}
        public mutating func appendLiteral(_ literal: String) {}
        public mutating func appendInterpolation<T>(_ value: T, privacy: LogPrivacy = .private) {}
    }
}
SWIFT

cat > "$H/Sources/MLXLLM/Registry.swift" <<'SWIFT'
// Stand-in for mlx-swift-lm's LLMTypeRegistry (an actor-backed ModelTypeRegistry).
public actor ModelTypeRegistry { public func contains(_ modelType: String) -> Bool { true } }
public enum LLMTypeRegistry { public static let shared = ModelTypeRegistry() }
SWIFT

cat > "$H/Sources/Shell/Stubs.swift" <<'SWIFT'
@_exported import Observation
// Stand-ins for app types the checked files use but which need Apple-only modules.
#if canImport(FoundationNetworking)
@_exported import FoundationNetworking
#endif
import Foundation
public actor KeychainService {
    public static let shared = KeychainService()
    public func store(key: String, value: String) throws {}
    public func retrieve(key: String) throws -> String? { nil }
    public func delete(key: String) throws {}
}
enum MLXHub {
    static func download(huggingFaceId: String, revision: String = "main", token: String? = nil,
                         progress: @Sendable @escaping (Progress) -> Void) async throws {}
    static func cacheDirectory(for huggingFaceId: String) -> URL? { nil }
    static func legacyCacheDirectory(for huggingFaceId: String) -> URL { URL(fileURLWithPath: "/") }
}
#if !canImport(Darwin)
extension URL { static var applicationSupportDirectory: URL { URL(fileURLWithPath: "/tmp/app-support") } }
#endif
SWIFT

cd "$H"
# Warnings are errors: the build fails on any warning.
swift build -Xswiftc -warnings-as-errors 2>&1 | tee "$H/build.log" | grep -E "error:|warning:" || true
tail -1 "$H/build.log"
grep -q "Build complete" "$H/build.log"

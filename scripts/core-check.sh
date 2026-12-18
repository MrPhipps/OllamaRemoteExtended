#!/usr/bin/env bash
# Tests the Foundation-only OnDeviceModelSource target and builds its DocC archive,
# without building the SwiftUI/MLX app. Works on Linux and macOS with a Swift toolchain.
#
# `swift test` in OllamaRemotePackage builds every test target, and the app's target
# needs SwiftUI and Metal, so this script builds a throwaway package that symlinks the
# same sources and tests.
#
# Output: .build/docs/OnDeviceModelSource.doccarchive (static-hosting layout).
# Full app documentation needs Xcode: see docs/phase-1-on-device-models.md.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PKG="$ROOT/OllamaRemotePackage"
WORK="${CORE_CHECK_DIR:-$ROOT/.build/core-check}"
OUT="${DOCS_OUT:-$ROOT/.build/docs/OnDeviceModelSource.doccarchive}"

mkdir -p "$WORK/Sources" "$WORK/Tests"
ln -sfn "$PKG/Sources/OnDeviceModelSource" "$WORK/Sources/OnDeviceModelSource"
ln -sfn "$PKG/Tests/OnDeviceModelSourceTests" "$WORK/Tests/OnDeviceModelSourceTests"
cat > "$WORK/Package.swift" <<'SWIFT'
// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "OnDeviceModelSourceCheck",
    platforms: [.iOS("27.0"), .macOS("26.0")],
    targets: [
        .target(name: "OnDeviceModelSource"),
        .testTarget(name: "OnDeviceModelSourceTests", dependencies: ["OnDeviceModelSource"]),
    ]
)
SWIFT

cd "$WORK"
echo "== Tests (warnings are errors)"
swift test -Xswiftc -warnings-as-errors

echo "== DocC"
SYMBOLS="$WORK/.build/symbol-graphs"
rm -rf "$SYMBOLS" "$OUT"
mkdir -p "$SYMBOLS" "$(dirname "$OUT")"
swift build --target OnDeviceModelSource -Xswiftc -warnings-as-errors \
    -Xswiftc -emit-symbol-graph -Xswiftc -emit-symbol-graph-dir -Xswiftc "$SYMBOLS"

if command -v xcrun >/dev/null 2>&1; then
    DOCC=(xcrun docc)
elif command -v docc >/dev/null 2>&1; then
    DOCC=(docc)
else
    # Linux toolchains ship docc next to swift without putting it on PATH.
    DOCC=("$(dirname "$(readlink -f "$(command -v swift)")")/docc")
fi

"${DOCC[@]}" convert "$PKG/Sources/OnDeviceModelSource/OnDeviceModelSource.docc" \
    --additional-symbol-graph-dir "$SYMBOLS" \
    --fallback-display-name OnDeviceModelSource \
    --fallback-bundle-identifier com.ollamaremote.OnDeviceModelSource \
    --transform-for-static-hosting \
    --warnings-as-errors \
    --output-path "$OUT"

echo "Documentation: $OUT"
echo "Preview: python3 -m http.server -d \"$OUT\" 8000, then open http://localhost:8000/documentation/ondevicemodelsource"

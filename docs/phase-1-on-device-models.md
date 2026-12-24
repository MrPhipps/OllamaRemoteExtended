# Phase 1: Add on-device models from a link

**User story:** users can add and run on-device models on iOS 27 from a repository URL, from Settings.

**Scope delivered:** Hugging Face (first, per your answer) and any direct `https://` folder. Ollama.com links are recognised and rejected with a pointer to the MLX version on Hugging Face. Other aggregators come later.

Branch: `work/gifted-rubin-kyspvt`.

## What changed

| Area | Files |
|------|-------|
| New pure target (no SwiftUI, no MLX; builds and tests on Linux) | `OllamaRemotePackage/Sources/OnDeviceModelSource/` covers link parsing, the Hugging Face metadata decode, the compatibility check, the memory estimate and the saved catalog. Tests are in `Tests/OnDeviceModelSourceTests/`, and the DocC catalog is `OnDeviceModelSource.docc`. |
| Inspect and download | `Services/Storage/ModelInspector.swift` (HF API and `config.json`, architecture check against `LLMTypeRegistry`), `DirectModelDownloader.swift`, `UserModelStore.swift` (catalog JSON in Application Support, HF token in the Keychain), `MLXHub.swift` (revision and token) |
| Model list | `LocalModelManager.swift` merges the built-in and user catalogs. Delete removes a user entry and its files. `LocalModel.swift` gains `revision`, `directBaseURL` and `init(userRecord:)`. |
| Inference | `OnDeviceProvider.swift` now runs `MLXLanguageModel` (MLXFoundationModels) through `LanguageModelSession` |
| UI | `Views/Settings/AddModelView.swift` (new), plus a "Your Models" section and the token section in `LocalModelsView.swift` |
| Platform | iOS 27.0 in `Package.swift`, `Config/Shared.xcconfig`, `project.pbxproj`, `README.md`, `CLAUDE.md` |

## Assumptions made while you were away (please review)

1. **Ollama links are rejected, not converted.** Ollama ships GGUF files, and MLX can't run GGUF. The error message points to `mlx-community` on Hugging Face. Ollama models stay on the Mac through Local Ollama.
2. **"Other aggregators" means a plain HTTPS folder** with fixed file names: `config.json`, `tokenizer.json`, `tokenizer_config.json`, and either `model.safetensors` or `model.safetensors.index.json` plus its shards. There is no per-site API.
3. **Memory rule:** weights × 1.15 + 500 MB must fit in 63% of device RAM. I tuned these numbers so the rule reproduces the built-in catalog's "minimum device memory" values. A model that doesn't fit is shown as "Cannot Add".
4. **The Hugging Face token is used only for user-added models,** and is sent only to `huggingface.co`, `www.huggingface.co` and `hf.co`. The check is an exact host match, not a suffix match.
5. **Deleting a user model removes its entry and its files.** Files shared with a built-in entry (same repo) are kept.
6. **Chat history is trimmed by an estimate of 4 characters per token** to fit the context budget (`maxKVTokens - maxTokens`). This replaces the old KV-cache rotation, because `MLXLanguageModel` has no `maxKVSize`.
7. **The token count in the stats is the number of streamed updates.** Foundation Models streams snapshots, not tokens, so this is approximate.
8. **The new `OnDeviceModelSource` target departs a little from the single-feature-target pattern.** I added it so the rules can be tested and documented on Linux.
9. **I bumped the deployment target in README, CLAUDE.md and the pbxproj** (project-level 18.4 → 27.0), as well as in Package.swift and xcconfig.

## Not verified here: needs your Mac (Xcode 27) and the iPhone 18 Pro

This container is Linux. It can't build SwiftUI, MLX (Metal), Security or `os`, so:

- **Verified on Linux:**
  - 33 tests for the core target pass.
  - DocC builds with `--warnings-as-errors`.
  - The changed storage and inspector files type-check against stubs (`scripts/shell-typecheck.sh`).
- **Unverified:**
  - every SwiftUI change;
  - `OnDeviceProvider` (the Foundation Models bridge);
  - the `MLXHub` changes (checked against the mlx-swift-lm 3.33 source signatures only);
  - the new `OnDeviceHistoryBudgetTests`.

### Highest risk

`LanguageModelSession(model:tools:transcript:)` with an `MLXLanguageModel`. The mlx-swift-lm tests only exercise `init(model:tools:instructions:)`. If the transcript init fails to compile or misbehaves, the fallback is:

- build the session with `instructions:` (the system prompt), then
- send earlier turns folded into the prompt text, or
- keep a long-lived session per conversation.

The change is confined to `runMLXInference` and `foundationTranscript(history:systemPrompt:)`.

### Device test plan

1. Build `OllamaRemote` for the iPhone 18 Pro. Run the package tests (`OllamaRemoteFeatureTests`).
2. Go to Settings → On-Device → Add a Model from a Link → `mlx-community/Qwen3-1.7B-4bit`.
   - Expect: Ready to Add, about 1 GB, 4 GB device.
   - Add it, let it download, then chat. Check that the replies stream and that thinking is hidden.
3. Add a GGUF-only repo (for example `Qwen/Qwen3-1.7B-GGUF`). Expect a GGUF problem, and Add stays disabled.
4. Add a gated repo (for example `meta-llama/Llama-3.2-1B-Instruct`):
   - with no token: expect a token problem;
   - after saving a token in the section below: expect Ready to Add.
5. Add a GPTQ repo (for example `Qwen/Qwen3-1.7B-GPTQ-Int8`, or any repo whose `config.json` has only `quantization_config`). Expect "quantized with GPTQ for other runtimes". An MXFP4 repo from mlx-community should show "4-bit MXFP4" and be addable.
6. Add a repo larger than the device's memory. Expect "Cannot Add" with the RAM it needs.
7. Paste `https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/main/` as a direct folder. Expect it to inspect and download through the direct path.
8. Quit and relaunch. The user models and their downloaded state should persist.
9. Delete a user model. Its storage should be freed and it should leave the model picker.
10. Paste an `ollama.com/library/...` link. Expect the "use the MLX version" message.

## Blockers and risks

- **Warnings are errors everywhere now.** `Config/Shared.xcconfig` sets `SWIFT_TREAT_WARNINGS_AS_ERRORS` and `GCC_TREAT_WARNINGS_AS_ERRORS`, and every target in `Package.swift` uses `.treatAllWarnings(as: .error)`. Dependencies are not affected. The first Xcode 27 build may stop on warnings in code that predates this PR, such as iOS 27 SDK deprecations. Fix those, don't turn the setting off.

- **Xcode 27 / iOS 27 SDK is required.** Foundation Models and MLXFoundationModels need it, and older devices lose the app.
- **Only architectures in mlx-swift-lm's `LLMTypeRegistry` run.** Others show "unsupported architecture" before any download.
- **Downloads run in the foreground.** No background `URLSession` in phase 1. Large models need the app open.
- **The memory estimate is a heuristic.** Long contexts can still run out of memory. `checkMemory` still runs before load.

## Where the FCIS refactor goes later

Search for `// FCIS:`:

- `LocalModel.swift`: the optional `huggingFaceId` / `directBaseURL` pair should become a sum type (built-in vs user, Hugging Face vs direct).
- `LocalModelManager.swift`: lookups by id across both lists happen in several views. A single catalog value with a lookup function belongs in the pure core.
- `ModelInspector.swift`: already the imperative shell. The effects (HTTP, registry lookup) are split from the pure rules in `ModelAssessor`.

The `OnDeviceModelSource` target is already a functional core: value types, typed throws, no I/O.

## Documentation (DocC)

- **Linux or Mac, core target:** `./scripts/core-check.sh`. It runs the tests, then writes `.build/docs/OnDeviceModelSource.doccarchive`, a static-hosting build. To preview it:

  ```
  python3 -m http.server -d .build/docs/OnDeviceModelSource.doccarchive 8000
  ```

  Then open http://localhost:8000/documentation/ondevicemodelsource.
- **Mac, whole app module:**

  ```
  xcodebuild docbuild -workspace OllamaRemote.xcworkspace -scheme OllamaRemote -destination generic/platform=iOS
  ```

  The full app module can't be built on Linux.

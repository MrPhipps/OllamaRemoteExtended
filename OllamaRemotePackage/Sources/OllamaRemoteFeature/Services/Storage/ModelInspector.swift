import Foundation
import MLXLLM
import OnDeviceModelSource

/// Fetches what is needed to judge a model link — file list, `config.json`, gating —
/// without downloading weights, then asks `ModelAssessor` for the verdict.
// FCIS: the effects (HTTP, registry lookup) and the pure rules are already split;
// this enum is the imperative shell for OnDeviceModelSource.
enum ModelInspector {
    static func inspect(_ reference: ModelReference) async throws(ModelInspectionError) -> ModelAssessment {
        let token = await HuggingFaceToken.load()
        switch reference {
        case .huggingFace(let repo, let revision):
            return try await inspectHuggingFace(reference: reference, repo: repo, revision: revision, token: token)
        case .directURL(let base):
            return try await inspectDirect(reference: reference, base: base)
        }
    }

    // MARK: Hugging Face

    private static func inspectHuggingFace(
        reference: ModelReference,
        repo: HuggingFaceRepoID,
        revision: String,
        token: String?
    ) async throws(ModelInspectionError) -> ModelAssessment {
        guard let apiURL = HuggingFaceModelInfo.apiURL(repo: repo, revision: revision) else {
            throw .invalidAddress
        }
        let (data, status) = try await fetch(apiURL, token: token)
        switch status {
        case 200:
            break
        case 401, 404:
            // The Hub answers 401 for both missing and private repositories.
            throw .notFound(hasToken: token != nil)
        case 403:
            throw .accessDenied
        default:
            throw .httpStatus(status)
        }

        let info: HuggingFaceModelInfo
        do {
            info = try JSONDecoder().decode(HuggingFaceModelInfo.self, from: data)
        } catch {
            throw .unreadableResponse
        }

        // config.json is small and holds model_type, quantization and context length.
        var config: ModelConfigSummary?
        if info.files.contains(where: { $0.path == "config.json" }),
           let configURL = HuggingFaceModelInfo.fileURL(repo: repo, revision: revision, path: "config.json") {
            let (configData, configStatus) = try await fetch(configURL, token: token)
            if configStatus == 200 {
                config = try? ModelConfigSummary(configJSON: configData)
            }
        }

        return ModelAssessor.assess(AssessmentInput(
            reference: reference,
            files: info.files,
            config: config,
            architecture: await architectureSupport(config?.modelType),
            gated: info.gated,
            isDisabled: info.isDisabled,
            hasToken: token != nil,
            hasChatTemplate: info.hasChatTemplate,
            tags: info.tags,
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory
        ))
    }

    // MARK: Direct HTTPS folder

    private static func inspectDirect(
        reference: ModelReference,
        base: URL
    ) async throws(ModelInspectionError) -> ModelAssessment {
        let manifest = try await DirectModelFiles.resolve(base: base)
        let config = try? ModelConfigSummary(configJSON: manifest.configData)

        return ModelAssessor.assess(AssessmentInput(
            reference: reference,
            files: manifest.files,
            config: config,
            architecture: await architectureSupport(config?.modelType),
            hasChatTemplate: manifest.hasChatTemplate,
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory
        ))
    }

    // MARK: Helpers

    /// Whether the linked mlx-swift-lm can build this architecture.
    static func architectureSupport(_ modelType: String?) async -> ArchitectureSupport {
        guard let modelType else { return .unknown }
        return await LLMTypeRegistry.shared.contains(modelType) ? .supported : .unsupported
    }

    static let huggingFaceHosts: Set<String> = ["huggingface.co", "www.huggingface.co", "hf.co"]

    /// GET with an optional Hugging Face token. Returns the body and status code.
    static func fetch(
        _ url: URL,
        token: String? = nil,
        method: String = "GET"
    ) async throws(ModelInspectionError) -> (Data, Int) {
        var request = URLRequest(url: url, timeoutInterval: 30)
        request.httpMethod = method
        // Send the token only to the Hub itself, never to a direct-folder host.
        if let token, let host = url.host?.lowercased(), huggingFaceHosts.contains(host) {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse else { throw ModelInspectionError.unreadableResponse }
            return (data, http.statusCode)
        } catch let error as ModelInspectionError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch let error as URLError where error.code == .cancelled {
            throw .cancelled
        } catch {
            throw .network(error.localizedDescription)
        }
    }
}

/// The files a direct-URL folder serves, found by probing fixed names.
struct DirectModelFiles: Sendable {
    let base: URL
    let files: [RepositoryFile]
    let configData: Data
    let hasChatTemplate: Bool

    /// Probes `base` for the files in `DirectModelManifest`. Throws when
    /// `config.json` is missing; other gaps are reported by the assessment.
    static func resolve(base: URL) async throws(ModelInspectionError) -> DirectModelFiles {
        let (configData, configStatus) = try await ModelInspector.fetch(base.appending(path: "config.json"))
        guard configStatus == 200 else { throw .directFolderMissingConfig(configStatus) }
        var files = [RepositoryFile(path: "config.json", size: Int64(configData.count))]

        var hasChatTemplate = false
        let (tokenizerConfig, tokenizerConfigStatus) = try await ModelInspector.fetch(
            base.appending(path: "tokenizer_config.json"))
        if tokenizerConfigStatus == 200 {
            files.append(RepositoryFile(path: "tokenizer_config.json", size: Int64(tokenizerConfig.count)))
            hasChatTemplate = TokenizerConfigFacts.hasChatTemplate(tokenizerConfig)
        }

        let (index, indexStatus) = try await ModelInspector.fetch(
            base.appending(path: DirectModelManifest.shardIndexFile))
        var weightNames = [DirectModelManifest.singleWeightsFile]
        if indexStatus == 200 {
            files.append(RepositoryFile(path: DirectModelManifest.shardIndexFile, size: Int64(index.count)))
            do {
                weightNames = try DirectModelManifest.shardNames(fromIndex: index)
            } catch {
                throw .unreadableResponse
            }
        }

        let probed = ["tokenizer.json"] + weightNames + DirectModelManifest.optionalFiles
        for name in probed {
            if let size = try await headSize(base.appending(path: name)) {
                files.append(RepositoryFile(path: name, size: size))
                if name.hasPrefix("chat_template") { hasChatTemplate = true }
            }
        }
        return DirectModelFiles(base: base, files: files, configData: configData, hasChatTemplate: hasChatTemplate)
    }

    /// The file's size from a HEAD request, or `nil` when the server does not have it.
    private static func headSize(_ url: URL) async throws(ModelInspectionError) -> Int64? {
        var request = URLRequest(url: url, timeoutInterval: 30)
        request.httpMethod = "HEAD"
        do {
            let (_, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { return nil }
            return http.expectedContentLength >= 0 ? http.expectedContentLength : 0
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .network(error.localizedDescription)
        }
    }
}

/// Why a model link could not be checked.
public enum ModelInspectionError: Error, Equatable, Sendable {
    case invalidAddress
    case notFound(hasToken: Bool)
    case accessDenied
    case httpStatus(Int)
    case unreadableResponse
    case directFolderMissingConfig(Int)
    case network(String)
    case cancelled

    public var message: String {
        switch self {
        case .invalidAddress:
            return "That address cannot be used."
        case .notFound(let hasToken):
            return hasToken
                ? "No model was found there, or your Hugging Face token cannot see it."
                : "No model was found there. If it is private, add a Hugging Face access token first."
        case .accessDenied:
            return "Hugging Face refused access. Accept the model's terms on huggingface.co with the account your token belongs to."
        case .httpStatus(let status):
            return "The server answered with HTTP \(status)."
        case .unreadableResponse:
            return "The server's answer could not be read."
        case .directFolderMissingConfig(let status):
            return "No config.json was found in that folder (HTTP \(status)). Link to the folder that holds the model's files."
        case .network(let detail):
            return "Network error: \(detail)"
        case .cancelled:
            return "Cancelled."
        }
    }
}

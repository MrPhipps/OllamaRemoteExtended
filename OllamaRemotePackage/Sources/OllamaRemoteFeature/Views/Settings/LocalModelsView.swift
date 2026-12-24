import SwiftUI

public struct LocalModelsView: View {
    @State private var modelManager = LocalModelManager.shared
    @State private var showDeleteConfirmation = false
    @State private var modelToDelete: LocalModel?
    @State private var errorMessage: String?
    @State private var showAddModel = false

    public init() {}

    public var body: some View {
        List {
            Section {
                Button {
                    showAddModel = true
                } label: {
                    Label("Add a Model from a Link", systemImage: "link.badge.plus")
                }
                .accessibilityIdentifier("addModelButton")
                .accessibilityHint("Add an MLX model from Hugging Face or an HTTPS folder")

                if !modelManager.userModels.isEmpty {
                    modelRows(modelManager.userModels)
                }
            } header: {
                Label("Your Models", systemImage: "person.crop.circle")
            } footer: {
                Text("Paste a Hugging Face repository (for example mlx-community/Qwen3-1.7B-4bit) or an HTTPS folder of MLX files. The app checks the model fits this device before downloading.")
            }

            Section {
                modelRows(LocalModel.bonsaiModels)
            } header: {
                Label("Bonsai: 1-bit & Ternary Qwen", systemImage: "leaf.fill")
            } footer: {
                Text("Bonsai models from PrismML squeeze Qwen into 1-bit or ternary weights, so an 8B model fits in 1.3 GB.")
            }

            Section {
                modelRows(LocalModel.standardModels)
            } header: {
                Label("MLX Models (Apple Silicon)", systemImage: "bolt.fill")
            } footer: {
                Text("Optimized for Apple Silicon. Models are downloaded from Hugging Face and run locally using MLX.")
            }

            HuggingFaceTokenSection()

            if !modelManager.downloadedModels.isEmpty {
                Section("Storage") {
                    HStack {
                        Text("Downloaded Models")
                        Spacer()
                        Text("\(modelManager.downloadedModels.count)")
                            .foregroundStyle(.secondary)
                    }

                    HStack {
                        Text("Total Size")
                        Spacer()
                        Text(totalSize)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Section {
                VStack(alignment: .leading, spacing: 8) {
                    Label("MLX Powered", systemImage: "bolt.fill")
                        .font(.headline)
                        .foregroundStyle(.tint)

                    Text("MLX models run efficiently on Apple Silicon. All processing happens locally on your device with no data sent externally.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 4)
            }
        }
        .navigationTitle("Local Models")
        .sheet(isPresented: $showAddModel) {
            AddModelView { model in
                Task { await downloadModel(model) }
            }
        }
        .alert("Delete Model", isPresented: $showDeleteConfirmation) {
            Button("Cancel", role: .cancel) {}
            Button("Delete", role: .destructive) {
                if let model = modelToDelete {
                    deleteModel(model)
                }
            }
        } message: {
            if let model = modelToDelete {
                Text(model.isUserAdded
                    ? "Delete \(model.displayName)? Its files and its entry in Your Models are removed."
                    : "Delete \(model.displayName)? This will free up storage space.")
            }
        }
        .alert("Local Models", isPresented: .constant(errorMessage != nil)) {
            Button("OK") {
                errorMessage = nil
            }
        } message: {
            if let errorMessage {
                Text(errorMessage)
            }
        }
    }

    private func modelRows(_ models: [LocalModel]) -> some View {
        ForEach(models) { model in
            ModelRowView(
                model: model,
                modelManager: modelManager,
                onDownload: { await downloadModel(model) },
                onDelete: { confirmDelete(model) }
            )
        }
    }

    private func downloadModel(_ model: LocalModel) async {
        do {
            try await modelManager.downloadModel(model)
        } catch is CancellationError {
            // The user stopped the download; nothing to report.
        } catch let error as URLError where error.code == .cancelled {
            // Same, surfaced by URLSession.
        } catch {
            errorMessage = "Download failed: \(error.localizedDescription)"
        }
    }

    private func confirmDelete(_ model: LocalModel) {
        modelToDelete = model
        showDeleteConfirmation = true
    }

    private func deleteModel(_ model: LocalModel) {
        do {
            try modelManager.deleteModel(model)
        } catch {
            errorMessage = "Could not delete \(model.displayName): \(error.localizedDescription)"
        }
        modelToDelete = nil
    }

    private var totalSize: String {
        // A built-in and a user entry can share one Hub repository; count its files once.
        var seenDirectories = Set<URL>()
        let totalBytes = modelManager.allModels
            .filter { model in
                guard modelManager.isModelDownloaded(model),
                      let directory = LocalModelManager.filesDirectory(of: model)
                else { return false }
                return seenDirectories.insert(directory).inserted
            }
            .compactMap { modelManager.diskUsage(of: $0) }
            .reduce(0, +)
        return ByteCountFormatter.string(fromByteCount: totalBytes, countStyle: .file)
    }
}

struct ModelRowView: View {
    @Environment(\.openURL) private var openURL
    let model: LocalModel
    let modelManager: LocalModelManager
    let onDownload: () async -> Void
    let onDelete: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(model.displayName)
                            .font(.headline)

                        if let url = model.huggingFaceURL {
                            Button {
                                openURL(url)
                            } label: {
                                Image(systemName: "arrow.up.right.square")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("View \(model.displayName) on Hugging Face")
                        }
                    }

                    HStack(spacing: 8) {
                        badge(model.parameters)
                        badge(model.quantization)

                        Text(model.size)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }

                    if let summary = model.summary {
                        Text(summary)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }

                    if !model.fitsThisDevice {
                        Label("Needs \(model.minimumDeviceMemoryGB) GB of RAM", systemImage: "memorychip")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }

                Spacer()

                actionButton
            }

            if modelManager.downloadingModels.contains(model.id) {
                ProgressView(value: modelManager.downloadProgress[model.id] ?? 0) {
                    Text("\(Int((modelManager.downloadProgress[model.id] ?? 0) * 100))%")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func badge(_ text: String) -> some View {
        Text(text)
            .font(.caption)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(.tint.opacity(0.1), in: Capsule())
    }

    @ViewBuilder
    private var actionButton: some View {
        if modelManager.downloadingModels.contains(model.id) {
            Button {
                modelManager.cancelDownload(for: model)
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .foregroundStyle(.red)
            }
            .accessibilityLabel("Cancel download of \(model.displayName)")
        } else if modelManager.downloadedModels.contains(model.id) {
            Menu {
                if let url = model.huggingFaceURL {
                    Button {
                        openURL(url)
                    } label: {
                        Label("View on HuggingFace", systemImage: "arrow.up.right.square")
                    }
                }

                Divider()

                Button(role: .destructive) {
                    onDelete()
                } label: {
                    Label("Delete", systemImage: "trash")
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(.green)
                    Text("Downloaded")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        } else {
            if model.isUserAdded {
                Button(role: .destructive) {
                    onDelete()
                } label: {
                    Image(systemName: "trash")
                }
                .buttonStyle(.borderless)
                .accessibilityLabel("Remove \(model.displayName)")
            }
            Button {
                Task {
                    await onDownload()
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "arrow.down.circle")
                    Text("Download")
                        .font(.caption)
                }
            }
            .buttonStyle(.borderedProminent)
            .buttonBorderShape(.capsule)
            .controlSize(.small)
            .disabled(!model.fitsThisDevice)
            .accessibilityHint(
                model.fitsThisDevice
                    ? "Downloads \(model.size)"
                    : "This device does not have enough memory for this model"
            )
        }
    }
}

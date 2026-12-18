import OnDeviceModelSource
import SwiftUI

/// Settings sheet: paste a model link, see whether it fits this device, then add it.
struct AddModelView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var modelManager = LocalModelManager.shared
    @State private var input = ""
    @State private var state: CheckState = .idle
    @FocusState private var inputFocused: Bool

    /// Called with the added model; the caller starts its download.
    let onAdd: (LocalModel) -> Void

    enum CheckState: Equatable {
        case idle
        case checking
        case checked(ModelAssessment)
        case failed(String)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("owner/name or https://…", text: $input, axis: .vertical)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                        .focused($inputFocused)
                        .submitLabel(.go)
                        .onSubmit(check)
                        .accessibilityLabel("Model link")
                        .accessibilityIdentifier("addModelLinkField")
                        .onChange(of: input) { state = .idle }

                    Button(action: check) {
                        if state == .checking {
                            HStack {
                                ProgressView()
                                Text("Checking…")
                            }
                        } else {
                            Text("Check Model")
                        }
                    }
                    .disabled(input.trimmingCharacters(in: .whitespaces).isEmpty || state == .checking)
                    .accessibilityIdentifier("checkModelButton")
                } header: {
                    Text("Link")
                } footer: {
                    Text("Hugging Face: owner/name or a huggingface.co link (a /tree/<branch> link picks that branch). Other sites: an https:// folder that serves config.json, tokenizer.json and .safetensors files.")
                }

                switch state {
                case .idle, .checking:
                    EmptyView()
                case .failed(let message):
                    Section {
                        Label(message, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                    }
                case .checked(let assessment):
                    AssessmentSection(assessment: assessment)
                }
            }
            .navigationTitle("Add Model")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Add") { add() }
                        .disabled(!canAdd)
                        .accessibilityIdentifier("addModelConfirmButton")
                        .accessibilityHint("Adds the model and starts downloading it")
                }
            }
            .onAppear { inputFocused = true }
        }
    }

    private var canAdd: Bool {
        guard case .checked(let assessment) = state else { return false }
        return assessment.isRunnable
    }

    private func check() {
        let reference: ModelReference
        do {
            reference = try ModelReference.parse(input)
        } catch {
            state = .failed(error.message)
            return
        }
        state = .checking
        let checkedInput = input
        Task {
            let result: CheckState
            do {
                result = .checked(try await ModelInspector.inspect(reference))
            } catch {
                result = .failed(error.message)
            }
            // Drop the answer if the link changed while the check ran.
            guard input == checkedInput else { return }
            state = result
        }
    }

    private func add() {
        guard case .checked(let assessment) = state else { return }
        do {
            let model = try modelManager.addUserModel(assessment)
            onAdd(model)
            dismiss()
        } catch {
            state = .failed("Could not save the model: \(error.localizedDescription)")
        }
    }
}

/// What the check found: size and precision, blocking issues, and notes.
private struct AssessmentSection: View {
    let assessment: ModelAssessment

    var body: some View {
        Section {
            LabeledContent("Name", value: assessment.displayName)
            if let parameters = assessment.parameterLabel {
                LabeledContent("Parameters", value: parameters)
            }
            LabeledContent("Precision", value: assessment.quantizationLabel)
            LabeledContent("Download", value: ByteCountFormatter.string(fromByteCount: assessment.downloadBytes, countStyle: .file))
            LabeledContent("Needs", value: "\(assessment.minimumDeviceMemoryGB) GB RAM device")
            if let type = assessment.modelType {
                LabeledContent("Architecture", value: type)
            }
            if let context = assessment.contextLength {
                LabeledContent("Context", value: "\(context.formatted()) tokens")
            }
            LabeledContent("Source", value: assessment.reference.sourceName)
        } header: {
            Text(assessment.isRunnable ? "Ready to Add" : "Cannot Add")
        }

        if !assessment.issues.isEmpty {
            Section("Problems") {
                ForEach(assessment.issues, id: \.self) { issue in
                    Label(issue.message, systemImage: "xmark.octagon.fill")
                        .foregroundStyle(.red)
                }
            }
        }

        if !assessment.notes.isEmpty {
            Section("Notes") {
                ForEach(assessment.notes, id: \.self) { note in
                    Label(note.message, systemImage: "info.circle")
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}

/// Saves a Hugging Face access token for gated or private repositories.
struct HuggingFaceTokenSection: View {
    @State private var token = ""
    @State private var hasSavedToken = false
    @State private var message: String?

    var body: some View {
        Section {
            if hasSavedToken {
                HStack {
                    Label("Token saved", systemImage: "key.fill")
                    Spacer()
                    Button("Remove", role: .destructive) { remove() }
                        .accessibilityIdentifier("removeHuggingFaceTokenButton")
                }
            } else {
                SecureField("hf_…", text: $token)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .accessibilityLabel("Hugging Face access token")
                    .accessibilityIdentifier("huggingFaceTokenField")
                Button("Save Token") { save() }
                    .disabled(token.trimmingCharacters(in: .whitespaces).isEmpty)
                    .accessibilityIdentifier("saveHuggingFaceTokenButton")
            }
            if let message {
                Text(message).font(.caption).foregroundStyle(.secondary)
            }
        } header: {
            Text("Hugging Face Access Token")
        } footer: {
            Text("Only needed for gated or private models, such as Llama or Gemma. Create a read token at huggingface.co → Settings → Access Tokens. It is stored in the Keychain and sent only to huggingface.co.")
        }
        .task { hasSavedToken = await HuggingFaceToken.load() != nil }
    }

    private func save() {
        let value = token
        Task {
            do {
                try await HuggingFaceToken.save(value)
                token = ""
                hasSavedToken = true
                message = nil
            } catch {
                message = "Could not save the token: \(error.localizedDescription)"
            }
        }
    }

    private func remove() {
        Task {
            do {
                try await HuggingFaceToken.delete()
                hasSavedToken = false
                message = nil
            } catch {
                message = "Could not remove the token: \(error.localizedDescription)"
            }
        }
    }
}

# ``OnDeviceModelSource``

Decide whether a model a user adds in Settings can be downloaded and run on this device with MLX.

## Overview

Ollama Remote runs on-device models with [MLX Swift](https://github.com/ml-explore/mlx-swift) through
[mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm). Besides the built-in catalog, a user can
paste a Hugging Face repository or an HTTPS folder link in **Settings → On-Device → Manage Local Models → Add Model**.

This module holds the rules for that flow and nothing else. It imports only Foundation: no SwiftUI,
no MLX and no networking. The app's shell fetches the facts (the Hub API response, `config.json`,
whether mlx-swift-lm implements the architecture) and hands them here; this module returns a verdict.
Because it has no Apple-only dependencies it builds, tests and generates this documentation on Linux too.

The flow:

1. ``ModelReference/parse(_:)`` reads what the user typed.
2. The shell fetches ``HuggingFaceModelInfo`` (or probes a direct folder using ``DirectModelManifest``)
   and reads `config.json` into a ``ModelConfigSummary``.
3. ``ModelAssessor/assess(_:)`` turns those facts into a ``ModelAssessment``: blocking ``ModelIssue``s
   and informational ``ModelNote``s.
4. A runnable assessment becomes a ``UserModelRecord`` saved in the ``UserModelCatalog``.

## Topics

### Essentials

- <doc:AddingAModel>
- ``ModelReference``
- ``ModelAssessor``
- ``ModelAssessment``

### Reading links

- ``ModelReference``
- ``HuggingFaceRepoID``
- ``ModelReferenceError``

### Repository facts

- ``HuggingFaceModelInfo``
- ``RepositoryFile``
- ``GatedAccess``
- ``ModelConfigSummary``
- ``WeightFormat``
- ``MLXQuantization``
- ``QuantizationScheme``
- ``MLXQuantizationMode``
- ``DirectModelManifest``
- ``TokenizerConfigFacts``
- ``ModelMetadataError``
- ``ArchitectureSupport``

### Verdicts

- ``AssessmentInput``
- ``ModelIssue``
- ``ModelNote``
- ``MemoryEstimate``

### Saved models

- ``UserModelRecord``
- ``UserModelCatalog``
- ``UserModelCatalogError``

# Medical Image Arsenal: Construction Guide

This document describes how the arsenal is assembled, built, tested, and run.
It is for developers working on this directory; the public project overview is
in [`README.md`](./README.md).

## Scope and architecture

The arsenal converts a complete OpenMedical `CTAnalysisTool` result into an
IWS-compatible graph. It includes a Rust library/provider, a standalone CLI, a
loopback-only HTTP service, a static browser representation, and an optional
Python bridge to an already available OpenMedical checkout.

```text
OpenMedical analysis JSON
        |
        v
Rust graph builder  ---> JSON graph / Graphviz DOT
        |
        +-------------> IWS ToolProvider

Local image ---> Rust CLI or loopback UI ---> Python adapter
                                             |
                                             v
                                 existing OpenMedical model
                                             |
                                             v
                                  same Rust graph builder
```

The provider is deliberately image-blind: it validates and transforms the
analysis result without reading files, calling a model, or using the network.
The separate CLI/UI inference path runs locally and uses the same graph
builder. The UI can copy or download a versioned handoff for an outer IWS host;
automatic Agent or panel dispatch is not implemented here. Registration in the
central IWS provider composition is also outside this directory.

## Directory map

| Path | Responsibility |
| --- | --- |
| `_tools/Cargo.toml`, `_tools/Cargo.lock` | Rust package definition and locked Rust dependencies |
| `_tools/src/lib.rs` | Input validation, graph construction, DOT export, and IWS `ToolProvider` |
| `_tools/src/main.rs` | CLI argument parsing, file I/O, and optional local inference invocation |
| `_tools/src/ui_server.rs` | Loopback HTTP API and static workspace serving |
| `_tools/python/openmedical_infer.py` | Local adapter for the existing OpenMedical inference code |
| `_representations/` | Static browser UI, styles, and imported-graph validation/tests |
| `_methodologies/` | Source mapping and graph semantics |
| `_source/README.md` | Upstream provenance and environment record |
| `medical_image_arsenal.md` | Tool use, IWS handoff, safety boundaries, and limitations |
| `README.md` | GitHub-facing overview and quick start |

The OpenMedical source, trained weights, datasets, and local image inputs are
not part of this directory.

## Build prerequisites

- Windows and PowerShell for the documented commands.
- A Rust toolchain supporting edition 2024.
- The sibling IWS tools crate referenced by `_tools/Cargo.toml`:
  `..\..\..\IWS_Agent\IWS_IPP_Agent_basic_tools` (relative to
  `_tools\Cargo.toml`). This local path dependency is required to build the
  provider; this directory is not a standalone Rust checkout.
- The Cargo dependencies in `_tools\Cargo.lock` available in the local Cargo
  cache when building with `--offline`.
- Node.js only for the browser graph-validation tests.

Optional image inference additionally requires a separately available
OpenMedical source checkout and an already prepared Python/PyTorch environment.
The bridge imports `torch`, `torchvision`, `numpy`, and Pillow from that
environment. It does not create an environment or install packages. The
supported profile is `openmedical.convnext_tiny.v5`; upstream source and
checkpoints remain outside this arsenal.

## Build and verification

Run from the `medical_image` directory:

```powershell
cargo fmt --manifest-path .\_tools\Cargo.toml -- --check
cargo test --offline --manifest-path .\_tools\Cargo.toml
cargo clippy --offline --manifest-path .\_tools\Cargo.toml --all-targets -- -D warnings
node --check .\_representations\app.js
node --check .\_representations\graph_validation.js
node --test .\_representations\graph_validation.test.cjs
```

Cargo commands use the local sibling tools crate and the lockfile. If an
offline command cannot resolve a dependency, confirm the expected sibling
checkout and local Cargo cache rather than removing `--offline` or modifying
the upstream environment as part of this arsenal.

## Input and graph contract

The IWS tool ID is `medical_image.build_knowledge_graph`. Its request contains
the complete OpenMedical result in the `analysis` property. The CLI accepts the
same result from a JSON file (`--input`) or standard input (`--input -`).
Validation requires 14 unique class assessments and checks value ranges and
model/prediction consistency; invalid input returns an error rather than a
partial graph.

The output uses `iws.medical_image.graph.v2` and includes an
`iws.medical_image.agent_handoff.v1` payload. It preserves source-provided
summary and per-class assessment values, with one analysis node, 14 finding
nodes, and 14 `assesses` edges. Health index and risk level are copied from the
analysis; they are not recalculated. The graph does not include image bytes,
file paths, patient identifiers, or unrecognized input fields.

For result conversion, from the project directory:

```powershell
cargo run --offline --manifest-path .\_tools\Cargo.toml -- --input 'C:\path\to\analysis.json' --output 'C:\path\to\medical-image-graph.json'
cargo run --offline --manifest-path .\_tools\Cargo.toml -- --input 'C:\path\to\analysis.json' --format dot --output 'C:\path\to\medical-image-graph.dot'
```

The default output format is JSON. The CLI writes to standard output when
`--output` is omitted, refuses to overwrite an existing output, and accepts
`--force` only when an output path is supplied.

## Optional local inference and browser workspace

The CLI selects Python from `--python`, then
`IWS_MEDICAL_IMAGE_PYTHON`, then the active Conda environment only when its
name is exactly `pytorch_env`. It will not silently choose another Python
interpreter. The adapter passes image bytes to the upstream model locally and
does not call the upstream Agent/API. It caps image input at 20 MiB and
25 megapixels.

After activating the existing environment, set the interpreter explicitly:

```powershell
conda activate pytorch_env
$env:IWS_MEDICAL_IMAGE_PYTHON = Join-Path $env:CONDA_PREFIX 'python.exe'
cargo run --offline --manifest-path .\_tools\Cargo.toml -- --image 'C:\path\to\image.png' --openmedical-root 'C:\path\to\OpenMedical' --output 'C:\path\to\medical-image-graph.json'
```

To serve the browser workspace:

```powershell
cargo run --offline --manifest-path .\_tools\Cargo.toml -- --serve --openmedical-root 'C:\path\to\OpenMedical' --python $env:IWS_MEDICAL_IMAGE_PYTHON
```

Open `http://127.0.0.1:8765/` (or the selected `--port`). The service binds to
`127.0.0.1`, requires same-origin requests, and does not write uploaded image
bytes to a temporary file. The UI has a separate model-load action, reuses the
loaded worker for subsequent analyses, and exposes the validated handoff through
copy/download only. Interpreter configuration is not reported as a loaded
model; the model is marked loaded only after successful initialization.

Detailed Python package versions and local environment checks are documented in
[`_tools/README.md`](./_tools/README.md).

## Data and release hygiene

- Keep local input images, analysis results, model checkpoints, and secrets out
  of tracked source. For local raster images and result files, use the
  root-level `local-data\` and `local-results\` directories; both are ignored.
- The `.gitignore` also excludes Rust build output, Python bytecode, common
  checkpoint formats, and common medical-imaging formats. It intentionally
  does not ignore source, documentation, `Cargo.lock`, or required
  configuration.
- Ignore rules are not a security boundary. Review `git status` and staged
  content before publishing; do not use patient data as a test fixture.
- Do not add OpenMedical source files, trained weights, or datasets to this
  directory. The source record notes the upstream license-file conflict; do
  not redistribute upstream code or artifacts based on that record.
- Treat model scores and source risk fields as fallible research outputs, not
  as diagnoses, clinical recommendations, or evidence of certainty.

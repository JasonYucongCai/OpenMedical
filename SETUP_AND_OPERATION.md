# IWS Medical Image Graph Arsenal

A local Rust tool, IWS `ToolProvider`, and browser workspace for validating
OpenMedical chest X-ray analysis results and presenting them as a provenance-
limited graph. The graph organizes source model outputs; it does not infer
clinical relationships or make diagnoses.

The CLI can also run the existing OpenMedical model locally through a small
Python adapter. OpenMedical source, model checkpoints, images, and datasets are
not included. The optional inference workflow requires a separately available
OpenMedical checkout and a preconfigured Python environment.

## What it contains

| Path | Purpose |
| --- | --- |
| [`_tools/`](./_tools/README.md) | Rust graph builder, CLI, local server, and IWS provider |
| [`_representations/`](./_representations/index.html) | Local browser workspace and graph validation |
| [`_methodologies/`](./_methodologies/) | Source mapping and graph semantics |
| [`_source/README.md`](./_source/README.md) | Upstream source and provenance record |
| [`medical_image_arsenal.md`](./medical_image_arsenal.md) | Usage, agent procedure, and limitations |
| [`project_readme.md`](./project_readme.md) | Construction and development guide |

## Quick start

Run commands from this directory in PowerShell. The Rust package uses the
existing sibling IWS tools crate at
`..\..\..\IWS_Agent\IWS_IPP_Agent_basic_tools`; the sibling checkout and cached
Cargo dependencies are required. `--offline` prevents Cargo from fetching
packages.

Show CLI options:

```powershell
cargo run --offline --manifest-path .\_tools\Cargo.toml -- --help
```

Convert a complete OpenMedical `CTAnalysisTool` result containing 14 unique
class assessments:

```powershell
cargo run --offline --manifest-path .\_tools\Cargo.toml -- --input 'C:\path\to\analysis.json' --output 'C:\path\to\medical-image-graph.json'
```

Use `--format dot` for Graphviz DOT output. Existing output files are not
overwritten unless `--force` is supplied. The graph and handoff schema versions
are `iws.medical_image.graph.v2` and `iws.medical_image.agent_handoff.v1`.

## Optional local inference

Image inference needs the existing `pytorch_env`, its PyTorch dependencies, and
a read-only OpenMedical source checkout. Nothing is installed by this project.
After activating the prepared environment, set the interpreter and run:

```powershell
conda activate pytorch_env
$env:IWS_MEDICAL_IMAGE_PYTHON = Join-Path $env:CONDA_PREFIX 'python.exe'
cargo run --offline --manifest-path .\_tools\Cargo.toml -- --image 'C:\path\to\image.png' --openmedical-root 'C:\path\to\OpenMedical' --output 'C:\path\to\medical-image-graph.json'
```

To use the browser workspace, add `--serve` instead of `--image` and provide
`--openmedical-root` and `--python $env:IWS_MEDICAL_IMAGE_PYTHON`. Then open
`http://127.0.0.1:8765/`. Details and exact environment requirements are in
[`_tools/README.md`](./_tools/README.md).

## Validation

From the project directory:

```powershell
cargo fmt --manifest-path .\_tools\Cargo.toml -- --check
cargo test --offline --manifest-path .\_tools\Cargo.toml
node --test .\_representations\graph_validation.test.cjs
```

## Data handling and limitations

The browser server binds to loopback. The graph provider accepts analysis JSON,
not images or file paths; local image inference runs in a local Python process.
The browser offers a copy/download handoff for the outer IWS host, but does not
dispatch to an Agent or panel automatically. Do not put patient identifiers,
images, results, checkpoints, or credentials in tracked files. The
[`.gitignore`](./.gitignore) covers common local-data locations and file types,
but is not a substitute for reviewing staged changes.

This project is for research and educational use only. Model scores and risk
fields may be wrong; outputs are not a diagnosis, medical advice, or a
substitute for a qualified clinician's review.

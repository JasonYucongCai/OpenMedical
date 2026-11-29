# Medical Image Graph Tool

## Runtime

- **Operating system:** Windows, PowerShell.
- **Implementation:** Rust 2024 edition; standalone Cargo package.
- **IWS boundary:** Existing `iws-agent-tools` `ToolProvider` contract.
- **Dependencies:** Existing `async-trait`, `serde`, `serde_json`, and the local
  `iws-agent-tools` crate. No new package was installed or fetched.
- **Validation:** The provider publishes request/result schemas and also
  performs typed deserialization and input-range checks.
- **Python/PyTorch:** The graph builder and provider are Rust-only. Optional
  image inference uses the minimal `python/openmedical_infer.py` adapter with
  the existing `pytorch_env` and read-only OpenMedical source checkout. No
  Conda environment or package is installed or modified here.
- **Network:** Not required. The optional browser workspace binds to loopback
  only and does not call external services.

The IWS representation is static HTML/CSS/JavaScript using browser built-ins.
The Rust `--serve` command provides its local API. Without the Rust service,
the page still imports and displays existing graph JSON; image inference
controls remain disabled.

## Build and tests

From this directory:

```powershell
cargo test --offline
cargo run --offline -- --help
node --test ..\_representations\graph_validation.test.cjs
```

`--offline` prevents Cargo from retrieving packages. The IWS provider dependency
is a local path dependency to the existing
`D:\20261016 Information Welfare System\IWS_Agent\IWS_IPP_Agent_basic_tools`
crate.

## Python inference requirements

The OpenMedical README specifies Python 3.10+ and PyTorch 2.0+. The inference
path imports `torch`, `torchvision >= 0.15.0`, `numpy >= 1.24.0`, and
`Pillow >= 10.0.0` from the already-provisioned `pytorch_env`. The upstream
`v5_stage2_latest.pth` checkpoint is discovered by `ct_model/inference.py`;
default discovery and an explicit local checkpoint override were both tested.

The upstream Gradio UI and DeepSeek agent additionally list
`gradio >= 5.0.0`, `openai >= 1.0.0`, and `python-dotenv >= 1.0.0`; its
training utilities list `scikit-learn >= 1.3.0`, `pandas >= 2.0.0`, and
`tqdm >= 4.65.0`. These packages are not needed by the Rust graph builder or
viewer. Do not install anything as part of this arsenal.

Verify the existing environment without changing it:

```powershell
conda activate pytorch_env
$env:IWS_MEDICAL_IMAGE_PYTHON = Join-Path $env:CONDA_PREFIX 'python.exe'
& $env:IWS_MEDICAL_IMAGE_PYTHON --version
& $env:IWS_MEDICAL_IMAGE_PYTHON -c "import torch, torchvision, numpy, PIL; print(torch.__version__, torchvision.__version__, numpy.__version__, PIL.__version__)"
```

Conda was not on `PATH` in the verification session, so the existing
`pytorch_env` interpreter was discovered and passed explicitly with `--python`.
The CLI refuses to silently use an unrelated Python installation. The existing
environment and source checkpoint were exercised successfully; no package or
environment was installed or modified. The Rust bridge sets
`PYTHONDONTWRITEBYTECODE=1` before importing OpenMedical so the read-only source
checkout does not receive Python bytecode-cache writes.

The verified environment reported torch `2.15.0+cpu`, torchvision `0.29.2+cpu`,
numpy `2.5.4`, and Pillow `13.0.0`. Default checkpoint discovery found
`v5_stage2_latest.pth` in the upstream project's `20260718 CT Prediction`
checkpoint directory; the worker reported CPU, AUC `0.806`, epoch `7`, stage
`2`. An explicit checkpoint override was also loaded successfully.

## End-to-end local image inference

The CLI can run model inference and graph construction in one invocation. It
selects the Python executable from `--python`, then
`IWS_MEDICAL_IMAGE_PYTHON`, then the active Conda environment when
`CONDA_DEFAULT_ENV` is exactly `pytorch_env`. It refuses to fall back to an
unrelated `python` on `PATH`.

After activating the already-provisioned environment:

```powershell
conda activate pytorch_env
$env:IWS_MEDICAL_IMAGE_PYTHON = Join-Path $env:CONDA_PREFIX 'python.exe'
cargo run --offline -- --image 'D:\path\to\image.png' --openmedical-root 'D:\Deepin\Programming\20260721 OpenMedical' --output 'D:\path\to\medical-image-graph.json'
```

The Rust CLI invokes the adapter without a shell, keeps inference local, and
passes image bytes over stdin to the adapter; it never sends the image path to
Python. The adapter suppresses upstream model logs and returns only a
whitelisted result plus model metadata. It does not call the DeepSeek/OpenAI
agent or send images to a network service. The graph-only provider remains
image-blind and accepts JSON results only.

The Rust CLI completed inference through the existing `pytorch_env` with both
default checkpoint discovery and an explicit checkpoint override. The Rust
service's model API distinguishes `interpreter_configured` from
`model_loaded`; before the explicit Load Model action it correctly reported an
available interpreter and an unloaded model. The browser workspace reuses the
loaded instance for subsequent analyses. Two successive browser analyses
completed; a malformed follow-up image failed without leaving prior results or
handoff enabled. The result card exposed the 0-100 meter (`93.3/100` for the
synthetic fixture), accessible value text, and colored risk summary. Its
synthetic image is a functional smoke fixture only, not medical evidence. No
packages were installed.

## IWS browser workspace

Start the local UI from this `_tools` directory, selecting the source checkout
and the existing `pytorch_env` interpreter:

```powershell
conda activate pytorch_env
$env:IWS_MEDICAL_IMAGE_PYTHON = Join-Path $env:CONDA_PREFIX 'python.exe'
cargo run --offline -- --serve --openmedical-root 'D:\Deepin\Programming\20260721 OpenMedical' --python $env:IWS_MEDICAL_IMAGE_PYTHON
```

Open `http://127.0.0.1:8765/`. The page supports model profile selection,
optional local `.pth` checkpoint path, local image import/preview, a distinct
Load Model step, analysis, health/risk and all per-class results, graph
inspection, and copy/download of `iws.medical_image.agent_handoff.v1`. The
supported catalog has only the OpenMedical ConvNeXt-Tiny v5 model; it does not
invent a model zoo. Load Model initializes the upstream `CTAnalysisTool` in a
persistent local Python worker. Successful analyses reuse that loaded model;
selecting a different checkpoint replaces the worker and loads the new
checkpoint. Leaving the override blank uses upstream checkpoint discovery.

If Conda is not available on `PATH`, set `IWS_MEDICAL_IMAGE_PYTHON` to the
absolute path of the existing `pytorch_env\python.exe` and pass it with
`--python`. Do not install packages to make this arsenal run.

The server binds only to `127.0.0.1`, requires same-origin requests, caps images
at 20 MiB and 25 megapixels, and streams bytes to the local Python worker
without writing an image temp file. Interpreter configuration is not presented
as a loaded model: the UI only reports loaded after the worker has initialized
the upstream tool and returned validated checkpoint metadata. It does not
retain or export image paths, image bytes, checkpoint paths, or patient
identifiers. The handoff contains the complete whitelisted OpenMedical analysis
fields and safe checkpoint metadata. It is copied or downloaded for the outer
IWS host to consume; no automatic agent/panel dispatch is implemented here.
The Load Model button remains disabled unless the Rust server resolves the
configured `pytorch_env` interpreter. It does not silently fall back to another
Python installation.

The representation's graph JSON import validates the complete class
assessments, graph-node/edge values, derived finding lists and counts, model
metadata, and source-analysis consistency before displaying the result or
enabling handoff copy/download.

The upstream UI's Load Model, local image input, Run Analysis, model metadata,
health/risk summary, and all 14 class assessments are represented in the IWS
workspace. The upstream DeepSeek Agent Analysis feature is intentionally not
recreated: copy/download gives the external IWS host a validated handoff to
consume, and no agent or panel dispatch occurs in this arsenal.

## Create an OpenMedical result

If an analysis result is already available, or if you need to inspect it
separately, use the already-installed `pytorch_env`; do not install
dependencies. From the OpenMedical source directory, run:

```powershell
conda activate pytorch_env
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location 'D:\Deepin\Programming\20260721 OpenMedical'
python -c "import json,sys; from pathlib import Path; from ct_model import load_model; from tools import get_ct_analysis_tool; load_model(); result=get_ct_analysis_tool().run(sys.argv[1]); Path(sys.argv[2]).write_text(json.dumps(result, indent=2), encoding='utf-8')" 'D:\path\to\image.png' 'analysis.json'
```

The example runs only the upstream model. Use a valid local image path in place
of the example path. The graph tool itself receives only the resulting JSON, not
the image.

## Convert a result

From this `_tools` directory:

```powershell
cargo run --offline -- --input 'D:\path\to\analysis.json' --output 'D:\path\to\medical-image-graph.json'
cargo run --offline -- --input 'D:\path\to\analysis.json' --format dot --output 'D:\path\to\medical-image-graph.dot'
```

Output files are created without overwriting existing files. Add `--force` only
when intentionally replacing the specified output. Omit `--output` to write to
standard output; use `--input -` to read JSON from standard input.

The input must be an OpenMedical result with 14 unique class labels. The graph
tool validates numeric ranges, model prediction consistency, and optional
positive/borderline counts. It returns an error instead of emitting a partial
graph.

## IWS provider contract

The library exports `MedicalImageGraphTools`, an idempotent provider with tool
ID `medical_image.build_knowledge_graph` (descriptor version `2`). The request
contains the analysis object in an `analysis` field. The returned graph is
versioned `iws.medical_image.graph.v2` and includes an
`iws.medical_image.agent_handoff.v1` payload.

The provider is compatible with the existing IWS tool interface, but is not
registered in the central provider composition because this task is limited to
`IWS_Aresenal\medical_image`.

## Change log

- 2026-11-26: Added the standalone Rust CLI and IWS `ToolProvider`; no packages
  were installed.
- 2026-11-26: Added a local PyTorch inference adapter so the CLI can run
  image-to-graph without editing the OpenMedical source checkout.
- 2026-11-26: Passed offline formatting, Clippy, tests, CLI JSON/DOT smoke tests,
  and browser representation checks.
- 2026-11-27: Added a loopback Rust UI server and complete local model/image
  workflow with a versioned external-Agent handoff.
- 2026-11-27: Expanded the graph response with model metadata and a complete
  versioned IWS Agent handoff; added a loopback browser workflow for model,
  checkpoint, image, analysis, results, and handoff export.
- 2026-11-27: Added a distinct persistent model-load lifecycle, strict imported
  graph/handoff consistency checks, and explicit host-consumed (manual
  copy/download) handoff wording.
- 2026-11-27: Verified the existing `pytorch_env` by running the Rust CLI with
  default and explicit checkpoint selection, then completing an end-to-end
  browser analysis with the Rust local service. All 15 offline Rust tests,
  five imported-graph validation tests, formatting, Clippy, and JavaScript
  syntax checks passed; no packages were installed.

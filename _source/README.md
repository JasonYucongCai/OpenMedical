# OpenMedical Source Record

## Source location

The source directory `D:\Deepin\Programming\20260721 OpenMedical` was available
and readable on 2026-11-26. It was used read-only. The implementation is based
on the output contract and labels in these files:

- `README.md`: project overview, documented model context, and research-use
  disclaimer.
- `tools\ct_analysis_tool.py`: `CTAnalysisTool.run()` result contract.
- `ct_model\model.py`: the 14 class labels.
- `ct_model\inference.py`: per-class output fields, thresholds, confidence and
  borderline logic, and analysis summary fields.
- `tools\tool_registry.py`: source tool discovery and invocation conventions.
- `ui\app.py`: existing OpenMedical UI flow.
- `requirements.txt`: upstream Python/PyTorch environment dependencies.

No OpenMedical source code, model checkpoint, image, or dataset was copied into
this arsenal. The optional local-inference CLI bridge imports `ct_model` and
`tools` from the specified read-only source root under the selected
`pytorch_env`; the Rust graph builder itself consumes the returned analysis
JSON only. `PYTHONDONTWRITEBYTECODE` is set for bridge imports so the
read-only source checkout receives no Python bytecode-cache writes. The `.env`
file and its contents were not read.

## Environment and license notes

The upstream result-generation workflow uses the existing `pytorch_env` Conda
environment. Environment requirements, invocation, and the successful
verification record are in [`../_tools/README.md`](../_tools/README.md). The
Rust graph tool does not install packages.

The OpenMedical README shows an MIT badge, while the repository's `LICENSE` file
contains Apache License 2.0 text. This conflict is recorded rather than resolved
here. No upstream implementation files are redistributed by this arsenal.

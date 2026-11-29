# Medical Image Arsenal Instructions

## Purpose

Convert a complete OpenMedical chest X-ray analysis result into an IWS graph for
inspection. The standalone Rust CLI can either consume an existing result JSON
or invoke the local OpenMedical model through the existing `pytorch_env`. The
graph is a structured view of source model output, not a medical ontology or
diagnostic system.

## Components

- **Tool:** `_tools`, Rust crate `medical-image-graph`, implementing
  `iws_agent_tools::ToolProvider` and a standalone CLI, plus a small Python
  adapter used only to call the upstream PyTorch inference code.
- **Methodology:** `_methodologies`, the SI-formatted source and mapping record.
- **Representation:** `_representations/index.html`, an IWS-styled local
  workflow with model/checkpoint controls, image import, analysis results,
  graph, and structured IWS Agent handoff.
- **Source:** `_source/README.md`, the external OpenMedical source record.

## Input and output

The provider tool ID is `medical_image.build_knowledge_graph`. Its request is
`{"analysis": <OpenMedical CTAnalysisTool result>}`. The analysis must contain
exactly 14 class results. The CLI accepts an OpenMedical result object directly
as JSON with `--input`, or runs a local image through OpenMedical with
`--image` and `--openmedical-root`. Image mode requires the existing
`pytorch_env`; see `_tools/README.md` for exact requirements and verification.

The output uses `iws.medical_image.graph.v2` and includes an
`iws.medical_image.agent_handoff.v1` payload:

- One `analysis` node records source-provided health index, risk level,
  temperature when supplied, and validated class counts.
- Fourteen `finding` nodes preserve each class label and its model probability,
  threshold, prediction, confidence, and severity weight.
- Fourteen directed `assesses` edges connect the analysis node to the class
  nodes. Edge properties mirror that class's model assessment.
- A negative prediction with probability greater than 0.3 is marked
  `borderline`, following OpenMedical's current result formatting. Other status
  values are `positive` and `negative`.

The graph does not include image bytes, file paths, patient identifiers, or
unknown input fields. Health index and risk level are copied from the source
result; they are not recalculated.

## Agent procedure

1. For IWS Agent tool calls, use only a result produced by OpenMedical. Pass
   the complete result in the `analysis` property; the provider does not read
   images or paths. If validation fails, report the error rather than emitting
   a partial graph.
2. For local end-to-end CLI use, select an image and the read-only OpenMedical
   project root. Activate the existing `pytorch_env` or pass its interpreter;
   do not fall back to another environment or install dependencies.
3. Describe nodes and edges as model assessments. Do not turn them into
   diagnoses, causal links, recommendations, or claims of clinical certainty.
4. Preserve source probabilities, thresholds, confidence values, and risk
   fields when presenting results. Use the local representation to inspect
   the full report and graph.
5. Do not send images, source paths, or identifiers to an external service. The
   adapter runs inference locally, and the graph does not retain those values.

The representation has a distinct model-load action and reuses the loaded
OpenMedical model in its local Python worker for subsequent analysis. It
reports an interpreter as configured separately from a model actually loaded.
The versioned Agent handoff is manually copied or downloaded for the outer IWS
host to consume; this arsenal does not automatically dispatch to an Agent or
agentic panel.

## IPP and runtime boundary

The provider is read-only and declares an idempotent replay policy with
`medical_image:read_analysis` authority. It performs bounded JSON validation
and deterministic transformation; it does not access the filesystem, network,
model weights, Python, or Conda. The separate CLI image mode reads a local image
through a local subprocess invocation of the upstream Python model and then
uses the same Rust graph builder. The central IWS provider composition is
outside the arsenal boundary and was not modified; the provider is ready for
registration by an authorized host change.

The model implementation and checkpoint remain in the OpenMedical source
checkout; this arsenal does not copy or modify them. The OpenMedical agent API
and DeepSeek interpretation are not invoked by either graph path. The Python
environment requirements are documented in `_tools/README.md`. Do not install
packages for this arsenal.

## Limitations

OpenMedical's scores and risk fields are model outputs and can be wrong. The
graph only preserves and organizes those outputs. It is for research and
educational use, not a medical device or a substitute for review by a qualified
radiologist.

IWS Medical Image Graph Methodology
OpenMedical - Chest X-ray Analysis Output

# 1. Abstract

## 1.1. Title

IWS Medical Image Graph Methodology

## 1.2. Keywords

Primary keywords: `(medical image, 1)`, `(knowledge graph, 1)`, `(OpenMedical, 1)`, `(IWS, 1)`.

Additional keywords: `(chest X-ray, 1)`, `(model assessment, 1)`, `(Rust, 1)`, `(IPP, 1)`.

## 1.3. Abstract

This document records the source mapping and transformation rules for converting
OpenMedical `CTAnalysisTool` results into the IWS medical image graph. The graph
preserves a source analysis summary and one assessment edge per pathology class.
It does not add medical knowledge, diagnoses, causal relationships, or patient
identity.

## 1.4. Outgoing Local Map

### 1.4.1. Source Map

- `D:\Deepin\Programming\20260721 OpenMedical\tools\ct_analysis_tool.py`:
  result-producing tool interface.
- `D:\Deepin\Programming\20260721 OpenMedical\ct_model\model.py`: class labels.
- `D:\Deepin\Programming\20260721 OpenMedical\ct_model\inference.py`: model
  output fields, probability thresholding, and borderline classification.
- `D:\20261016 Information Welfare System\IWS_Kernel\IPP_specification\IPP_v0.3.0_Specification.md`:
  language-neutral boundary and topology constraints.
- `D:\20261016 Information Welfare System\IWS_Kernel\Arsenal_framework\Arsenal_V0.0.3_framework.md`:
  tool/methodology/representation separation. The document content identifies
  itself as Arsenal framework v0.0.2.

### 1.4.2. Content Map

- [`../medical_image_arsenal.md`](../medical_image_arsenal.md): operational
  instructions.
- [`../_tools/README.md`](../_tools/README.md): runtime and CLI.
- [`../_source/README.md`](../_source/README.md): source provenance.
- [`../_tools/README.md`](../_tools/README.md): `pytorch_env` requirements and
  verification state for this Arsenal.

## 1.5. Incoming Local Map

### 1.5.1. Source Map

No upstream document links to this methodology record.

### 1.5.2. Content Map

- [`../README.md`](../README.md): arsenal overview and build log.
- [`../medical_image_arsenal.md`](../medical_image_arsenal.md): formal arsenal
  procedure.

## 1.6. References

- OpenMedical source files listed in Section 1.4.1, under
  `D:\Deepin\Programming\20260721 OpenMedical`.
- IPP v0.3.0 and the named Arsenal framework document listed in Section 1.4.1.
- OpenMedical `LICENSE`: Apache License 2.0 text; its README badge states MIT.
  The discrepancy is noted in `_source/README.md`; no upstream code is copied.

## 1.7. Key Data and Mathematical Equations

- **D1. Assessment set:** The current OpenMedical model returns 14 class
  assessments.
- **D2. Class fields:** `label`, `probability`, `threshold`, `prediction`,
  `pred_raw`, `confidence`, and `severity_weight`.
- **D3. Summary fields:** `health_index`, `risk_level`, and optional
  `temperature`, `num_positive`, and `num_borderline`.
- **D4. Graph relation:** Each class receives one directed `assesses` edge from
  the analysis node. This relation means only that the source model assessed
  the class.
- **D5. Borderline status:** `prediction == Negative` and
  `probability > 0.3`. This mirrors OpenMedical's current inference result
  formatting; it is not an independent clinical threshold.
- **D6. Privacy scope:** Unknown result fields, image paths, image bytes, and
  patient identifiers are not copied to the graph.

## 1.8. Table of Contents

- [1. Abstract](#1-abstract)
  - [1.1. Title](#11-title)
  - [1.2. Keywords](#12-keywords)
  - [1.3. Abstract](#13-abstract)
  - [1.4. Outgoing Local Map](#14-outgoing-local-map)
    - [1.4.1. Source Map](#141-source-map)
    - [1.4.2. Content Map](#142-content-map)
  - [1.5. Incoming Local Map](#15-incoming-local-map)
    - [1.5.1. Source Map](#151-source-map)
    - [1.5.2. Content Map](#152-content-map)
  - [1.6. References](#16-references)
  - [1.7. Key Data and Mathematical Equations](#17-key-data-and-mathematical-equations)
  - [1.8. Table of Contents](#18-table-of-contents)
  - [1.9. Version Log](#19-version-log)
- [2. Source Extraction](#2-source-extraction)
- [3. Extraction and Verification](#3-extraction-and-verification)
- [4. Post Processing](#4-post-processing)

## 1.9. Version Log

### 1.9.1. Scientific Infrastructure Version

SL_V3.0.9

### 1.9.2. Document Versions and Changes

| Version | Date | Changes |
| --- | --- | --- |
| 1.0 | 2026-11-26 | Recorded the OpenMedical result mapping, graph semantics, validation, and limitations. |
| 1.1 | 2026-11-27 | Documented the Rust-served local inference workspace, versioned external-Agent handoff, and successful `pytorch_env` inference verification. |
| 1.2 | 2026-11-27 | Matched the upstream persistent model-load lifecycle, strict graph-import consistency checks, and manual host-consumed handoff boundary. |
| 1.3 | 2026-11-27 | Added the accessible 0-100 health-index meter and source-risk styling; prevented stale handoff after a failed rerun. |

# 2. Source Extraction

## 2.1. Source result

`tools\ct_analysis_tool.py` exposes `CTAnalysisTool.run(image_path)` and
`run_from_pil(image)`, returning the result from `ChestXrayInference.predict`.
The result includes a `classes` array and source-generated summary fields.

## 2.2. Class taxonomy and evidence

`ct_model\model.py` defines these 14 classes in model order: Atelectasis,
Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia,
Infiltration, Mass, Nodule, Pleural_Thickening, Pneumonia, and Pneumothorax.

`ct_model\inference.py` emits the per-class probability, threshold, prediction,
raw prediction, confidence, and severity weight. It also emits `health_index`,
`risk_level`, and counts. The current source marks a class as borderline when
its prediction is negative and its rounded probability is greater than 0.3.

## 2.3. Transformation

The Rust graph builder validates 14 unique class labels, finite numeric ranges,
the agreement between `pred_raw` and `prediction`, and any supplied positive
and borderline counts. It preserves the input class order and values. It
creates one analysis node, 14 class nodes, and 14 `assesses` edges. It copies no
other input properties and makes no external calls.

The standalone CLI and loopback Rust workspace also have local-inference
support. A small Python bridge, invoked only with the existing `pytorch_env`,
imports the model and analysis tool from the read-only OpenMedical project and
writes the result JSON to standard output. The same Rust graph builder
validates that result and adds safe model metadata plus a whitelisted,
versioned handoff for the outer IWS host. The browser's distinct Load Model
action keeps the upstream model loaded in a persistent local worker for
subsequent analyses. The bridge does not call the upstream agent API, upload
images, or install packages.

# 3. Extraction and Verification

The source is software rather than a textbook or PDF; no source-page facsimiles
were created. The result shape was checked against `CTAnalysisTool.run()` and
the inference result construction. The label count and order were checked
against `PATHOLOGY_LABELS`; borderline semantics were checked against
`borderline_findings`.

The graph contract and tests verify a complete 14-class graph, copied
assessment values, derived status, count consistency, duplicate-label
rejection, invalid numeric rejection, prediction consistency, local-data
minimization, escaped DOT labels, interpreter selection, local UI request
handling, and imported graph/handoff equality across all assessment fields and
derived list/count invariants. The health index and risk level are not
independently recomputed.
Inference through the existing `pytorch_env` completed with both default
checkpoint discovery and an explicit checkpoint override. The Rust-served
browser workspace also completed an end-to-end synthetic-image run and
presented all 14 assessments, graph, and external-Agent handoff. The synthetic
input verifies the workflow only; it is not medical evidence. No packages were
installed.

# 4. Post Processing

## 4.1. Processing run - 2026-11-26

The source model result is represented as a graph with one analysis node and
one node per model class. A directed `assesses` edge preserves each class's
model values. The IWS provider contract and local UI consume the same
versioned graph shape. The local-inference adapter and shared Python setup
record were added without copying model weights or installing dependencies.
Model scores remain research outputs; no diagnosis or causal relationship is
inferred.

## 4.2. Processing run - 2026-11-27

The local Rust service resolved the existing `pytorch_env` interpreter and
completed model inference through the read-only OpenMedical checkout. The UI
displayed model provenance, all 14 class results, the 15-node/14-edge graph,
and a handoff containing the whitelisted analysis fields but no image bytes,
image path, checkpoint path, or identifiers. The versioned handoff is manually
copied or downloaded for the outer IWS host to consume. This arsenal does not
implement an agentic loop or automatic panel dispatch.

The IWS summary also provides an accessible 0-100 health-index meter and
source risk-level colors, without adding diagnostic interpretation. Starting a
new analysis clears the previous result and handoff, so an inference failure
cannot leave stale output available for export.

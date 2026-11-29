"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { validateGraph } = require("./graph_validation.js");

const labels = [
  "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
  "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
  "Pleural_Thickening", "Pneumonia", "Pneumothorax",
];
const classKeys = [
  "label", "probability", "threshold", "prediction", "pred_raw",
  "confidence", "severity_weight",
];

function makeGraph() {
  const classes = labels.map((label) => {
    const isPneumonia = label === "Pneumonia";
    const isHernia = label === "Hernia";
    return {
      label,
      probability: isPneumonia ? 0.9 : isHernia ? 0.4 : 0.05,
      threshold: isPneumonia ? 0.15 : isHernia ? 0.95 : 0.2,
      prediction: isPneumonia ? "Positive" : "Negative",
      pred_raw: isPneumonia ? 1 : 0,
      confidence: isPneumonia ? "HIGH" : "NEGATIVE",
      severity_weight: isPneumonia ? 0.9 : 0.5,
    };
  });
  const positives = classes.filter((item) => item.prediction === "Positive");
  const borderlines = classes.filter((item) =>
    item.prediction === "Negative" && item.probability > 0.3);
  const criticalMissed = classes.filter((item) =>
    item.prediction === "Negative"
      && item.probability > 0.3
      && ["Pneumothorax", "Pneumonia", "Mass", "Edema"].includes(item.label));
  const highConfidencePositives = classes.filter((item) =>
    item.prediction === "Positive"
      && item.confidence === "HIGH"
      && ["Pneumothorax", "Pneumonia", "Mass", "Edema"].includes(item.label));
  const model = {
    model_id: "openmedical.convnext_tiny.v5",
    name: "OpenMedical ConvNeXt-Tiny v5",
    checkpoint_name: "v5_stage2_latest.pth",
    best_auc: 0.806,
    epoch: 12,
    stage: 2,
    device: "cpu",
    temperature: 0.7,
    image_size: 512,
    num_classes: 14,
  };
  const analysis = {
    health_index: 93.3,
    risk_level: "MEDIUM",
    temperature: 0.7,
    class_count: 14,
    positive_count: positives.length,
    borderline_count: borderlines.length,
  };
  const nodeProperties = (item) => ({
    probability: item.probability,
    threshold: item.threshold,
    prediction: item.prediction,
    pred_raw: item.pred_raw,
    confidence: item.confidence,
    severity_weight: item.severity_weight,
    status: item.prediction === "Positive" ? "positive" : item.probability > 0.3 ? "borderline" : "negative",
  });
  const nodes = [
    { id: "analysis-1", kind: "analysis", label: "Chest X-ray model assessment", properties: { ...analysis } },
    ...classes.map((item, index) => ({
      id: `finding-${String(index + 1).padStart(2, "0")}`,
      kind: "finding",
      label: item.label,
      properties: nodeProperties(item),
    })),
  ];
  const edges = classes.map((item, index) => ({
    id: `assesses-${String(index + 1).padStart(2, "0")}`,
    from: "analysis-1",
    to: `finding-${String(index + 1).padStart(2, "0")}`,
    relation: "assesses",
    properties: nodeProperties(item),
  }));
  const disclaimer = "Research-only model output; not a diagnosis or clinical decision.";
  return {
    schema_version: "iws.medical_image.graph.v2",
    source: { project: "OpenMedical", component: "tools.CTAnalysisTool.run" },
    disclaimer,
    model: { ...model },
    analysis,
    agent_handoff: {
      schema_version: "iws.medical_image.agent_handoff.v1",
      model: { ...model },
      analysis: {
        health_index: analysis.health_index,
        temperature: analysis.temperature,
        risk_level: analysis.risk_level,
        classes,
        positive_findings: positives,
        borderline_findings: borderlines,
        num_positive: positives.length,
        num_borderline: borderlines.length,
        risk_details: ["High-confidence detection(s): Pneumonia (0.90)"],
        critical_missed: criticalMissed,
        high_conf_positives: highConfidencePositives,
      },
      disclaimer,
    },
    nodes,
    edges,
  };
}

function cloneGraph(graph = makeGraph()) {
  return JSON.parse(JSON.stringify(graph));
}

test("accepts a complete OpenMedical graph and matching handoff", () => {
  const graph = makeGraph();
  assert.equal(validateGraph(graph), graph);
});

test("rejects handoff changes to every whitelisted assessment field", () => {
  const changedValues = {
    label: "Changed",
    probability: 0.91,
    threshold: 0.16,
    prediction: "Positive",
    pred_raw: 1,
    confidence: "MEDIUM",
    severity_weight: 0.91,
  };
  for (const key of classKeys) {
    const graph = cloneGraph();
    graph.agent_handoff.analysis.classes[0][key] = changedValues[key];
    assert.throws(() => validateGraph(graph));
  }
});

test("rejects mutated assessment objects in derived finding lists", () => {
  const graph = cloneGraph();
  graph.agent_handoff.analysis.positive_findings[0].severity_weight = 0.2;
  assert.throws(() => validateGraph(graph), /finding lists|assessments/);
});

test("rejects inconsistent class counts and duplicate or omitted finding-list items", () => {
  const incorrectCount = cloneGraph();
  incorrectCount.agent_handoff.analysis.num_positive = 2;
  assert.throws(() => validateGraph(incorrectCount), /summary counts|handoff/);

  const missingFinding = cloneGraph();
  missingFinding.agent_handoff.analysis.borderline_findings = [];
  assert.throws(() => validateGraph(missingFinding), /summary counts|finding lists/);
});

test("rejects model and source-analysis metadata that disagree", () => {
  const mismatchedModel = cloneGraph();
  mismatchedModel.model.device = "cuda";
  assert.throws(() => validateGraph(mismatchedModel), /handoff|model/);

  const mismatchedTemperature = cloneGraph();
  mismatchedTemperature.model.temperature = 0.8;
  mismatchedTemperature.agent_handoff.model.temperature = 0.8;
  assert.throws(() => validateGraph(mismatchedTemperature), /temperature/);
});

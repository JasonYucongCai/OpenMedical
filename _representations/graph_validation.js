(() => {
"use strict";

const GRAPH_SCHEMA_VERSION = "iws.medical_image.graph.v2";
const HANDOFF_SCHEMA_VERSION = "iws.medical_image.agent_handoff.v1";
const MODEL_ID = "openmedical.convnext_tiny.v5";
const MODEL_NAME = "OpenMedical ConvNeXt-Tiny v5";
const CLASS_COUNT = 14;
const CRITICAL_LABELS = new Set(["Pneumothorax", "Pneumonia", "Mass", "Edema"]);
const CLASS_KEYS = ["label", "probability", "threshold", "prediction", "pred_raw", "confidence", "severity_weight"];
const NODE_ASSESSMENT_KEYS = [
  "probability", "threshold", "prediction", "pred_raw", "confidence", "severity_weight", "status",
];
const MODEL_KEYS = [
  "model_id", "name", "checkpoint_name", "best_auc", "epoch",
  "stage", "device", "temperature", "image_size", "num_classes",
];
const HANDOFF_KEYS = ["schema_version", "model", "analysis", "disclaimer"];
const HANDOFF_ANALYSIS_KEYS = [
  "health_index", "temperature", "risk_level", "classes", "positive_findings",
  "borderline_findings", "num_positive", "num_borderline", "risk_details",
  "critical_missed", "high_conf_positives",
];
const GRAPH_KEYS = [
  "schema_version", "source", "disclaimer", "model", "analysis",
  "agent_handoff", "nodes", "edges",
];
const ANALYSIS_KEYS = [
  "health_index", "risk_level", "temperature", "class_count",
  "positive_count", "borderline_count",
];
const PATHOLOGY_LABELS = [
  "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
  "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
  "Pleural_Thickening", "Pneumonia", "Pneumothorax",
];

function validateGraph(graph) {
  if (!isRecord(graph) || !hasExactKeys(graph, GRAPH_KEYS)
    || graph.schema_version !== GRAPH_SCHEMA_VERSION) {
    throw new Error(`Expected graph schema ${GRAPH_SCHEMA_VERSION}.`);
  }
  if (!isRecord(graph.source)
    || !hasExactKeys(graph.source, ["project", "component"])
    || graph.source.project !== "OpenMedical"
    || graph.source.component !== "tools.CTAnalysisTool.run") {
    throw new Error("Graph source metadata does not match the OpenMedical tool contract.");
  }
  if (typeof graph.disclaimer !== "string" || graph.disclaimer.length === 0
    || !validModel(graph.model)
    || !validAnalysis(graph.analysis)) {
    throw new Error("Graph model, analysis, or disclaimer metadata is missing or invalid.");
  }
  if (graph.analysis.temperature !== null
    && graph.model.temperature !== graph.analysis.temperature) {
    throw new Error("Graph model temperature does not match the source analysis.");
  }
  if (!isRecord(graph.agent_handoff)
    || !hasExactKeys(graph.agent_handoff, HANDOFF_KEYS)
    || graph.agent_handoff.schema_version !== HANDOFF_SCHEMA_VERSION
    || !validModel(graph.agent_handoff.model)
    || !sameModel(graph.agent_handoff.model, graph.model)
    || graph.agent_handoff.disclaimer !== graph.disclaimer
    || !validHandoffAnalysis(graph.agent_handoff.analysis, graph.analysis)) {
    throw new Error("IWS Agent handoff payload is missing, inconsistent, or invalid.");
  }
  if (!Array.isArray(graph.nodes) || !Array.isArray(graph.edges)
    || graph.nodes.length !== CLASS_COUNT + 1
    || graph.edges.length !== CLASS_COUNT) {
    throw new Error("Graph must contain one analysis node, 14 class nodes, and 14 edges.");
  }

  const analysisNode = graph.nodes[0];
  if (!isRecord(analysisNode)
    || !hasExactKeys(analysisNode, ["id", "kind", "label", "properties"])
    || analysisNode.id !== "analysis-1"
    || analysisNode.kind !== "analysis"
    || analysisNode.label !== "Chest X-ray model assessment"
    || !sameRecord(analysisNode.properties, graph.analysis)) {
    throw new Error("Analysis node properties do not match the graph summary.");
  }

  const handoffAnalysis = graph.agent_handoff.analysis;
  const classes = handoffAnalysis.classes;
  for (let index = 0; index < CLASS_COUNT; index += 1) {
    const assessment = classes[index];
    const finding = graph.nodes[index + 1];
    const edge = graph.edges[index];
    const expectedId = `finding-${String(index + 1).padStart(2, "0")}`;
    const expectedEdgeId = `assesses-${String(index + 1).padStart(2, "0")}`;
    if (!isRecord(finding)
      || !hasExactKeys(finding, ["id", "kind", "label", "properties"])
      || finding.id !== expectedId
      || finding.kind !== "finding"
      || finding.label !== PATHOLOGY_LABELS[index]
      || !isRecord(finding.properties)
      || !hasExactKeys(finding.properties, NODE_ASSESSMENT_KEYS)
      || !validClassAssessment(assessment)
      || assessment.label !== finding.label
      || !sameNodeAssessment(assessment, finding.properties)
      || finding.properties.status !== expectedStatus(finding.properties)) {
      throw new Error("Agent handoff assessments do not exactly match the source graph findings.");
    }
    if (!isRecord(edge)
      || !hasExactKeys(edge, ["id", "from", "to", "relation", "properties"])
      || edge.id !== expectedEdgeId
      || edge.from !== "analysis-1"
      || edge.to !== finding.id
      || edge.relation !== "assesses"
      || !sameRecord(edge.properties, finding.properties)) {
      throw new Error("Graph assessment edges do not match the source findings.");
    }
  }

  const positives = classes.filter((assessment) => assessment.prediction === "Positive");
  const borderlines = classes.filter((assessment) =>
    assessment.prediction === "Negative" && assessment.probability > 0.3);
  const criticalMissed = classes.filter((assessment) =>
    assessment.prediction === "Negative"
      && assessment.probability > 0.3
      && CRITICAL_LABELS.has(assessment.label));
  const highConfidencePositives = classes.filter((assessment) =>
    assessment.prediction === "Positive"
      && assessment.confidence === "HIGH"
      && CRITICAL_LABELS.has(assessment.label));
  if (handoffAnalysis.num_positive !== positives.length
    || handoffAnalysis.num_borderline !== borderlines.length
    || graph.analysis.positive_count !== positives.length
    || graph.analysis.borderline_count !== borderlines.length
    || !sameAssessments(handoffAnalysis.positive_findings, positives)
    || !sameAssessments(handoffAnalysis.borderline_findings, borderlines)
    || !sameAssessments(handoffAnalysis.critical_missed, criticalMissed)
    || !sameAssessments(handoffAnalysis.high_conf_positives, highConfidencePositives)) {
    throw new Error("Graph summary counts or handoff finding lists do not match all class assessments.");
  }
  return graph;
}

function validAnalysis(analysis) {
  return isRecord(analysis)
    && hasExactKeys(analysis, ANALYSIS_KEYS)
    && isFiniteInRange(analysis.health_index, 0, 100)
    && ["LOW", "MEDIUM", "HIGH"].includes(analysis.risk_level)
    && (analysis.temperature === null || isFiniteInRange(analysis.temperature, Number.MIN_VALUE, Number.MAX_VALUE))
    && analysis.class_count === CLASS_COUNT
    && isIntegerInRange(analysis.positive_count, 0, CLASS_COUNT)
    && isIntegerInRange(analysis.borderline_count, 0, CLASS_COUNT)
    && analysis.positive_count + analysis.borderline_count <= CLASS_COUNT;
}

function validHandoffAnalysis(analysis, graphAnalysis) {
  return isRecord(analysis)
    && hasExactKeys(analysis, HANDOFF_ANALYSIS_KEYS)
    && isFiniteInRange(analysis.health_index, 0, 100)
    && analysis.health_index === graphAnalysis.health_index
    && analysis.risk_level === graphAnalysis.risk_level
    && analysis.temperature === graphAnalysis.temperature
    && analysis.num_positive === graphAnalysis.positive_count
    && analysis.num_borderline === graphAnalysis.borderline_count
    && Array.isArray(analysis.classes)
    && analysis.classes.length === CLASS_COUNT
    && Array.isArray(analysis.positive_findings)
    && Array.isArray(analysis.borderline_findings)
    && Array.isArray(analysis.critical_missed)
    && Array.isArray(analysis.high_conf_positives)
    && Array.isArray(analysis.risk_details)
    && analysis.risk_details.length <= 16
    && analysis.risk_details.every((detail) =>
      typeof detail === "string" && detail.length > 0 && detail.length <= 1024
        && !/[\u0000-\u001f]/.test(detail))
    && analysis.classes.every(validClassAssessment);
}

function validClassAssessment(item) {
  return isRecord(item)
    && hasExactKeys(item, CLASS_KEYS)
    && typeof item.label === "string"
    && item.label.length > 0
    && isFiniteInRange(item.probability, 0, 1)
    && isFiniteInRange(item.threshold, 0, 1)
    && isFiniteInRange(item.severity_weight, 0, 1)
    && ["Positive", "Negative"].includes(item.prediction)
    && [0, 1].includes(item.pred_raw)
    && ((item.prediction === "Positive") === (item.pred_raw === 1))
    && ["HIGH", "MEDIUM", "LOW", "NEGATIVE"].includes(item.confidence);
}

function validModel(model) {
  return isRecord(model)
    && hasExactKeys(model, MODEL_KEYS)
    && model.model_id === MODEL_ID
    && model.name === MODEL_NAME
    && (model.checkpoint_name === null
      || (typeof model.checkpoint_name === "string"
        && model.checkpoint_name.length > 0
        && !/[\\/]/.test(model.checkpoint_name)
        && !/[\u0000-\u001f]/.test(model.checkpoint_name)))
    && optionalNumberInRange(model.best_auc, 0, 1)
    && optionalInteger(model.epoch)
    && optionalInteger(model.stage)
    && (model.device === null
      || (typeof model.device === "string"
        && model.device.length > 0
        && model.device.length <= 32
        && !/[\u0000-\u001f]/.test(model.device)))
    && (model.temperature === null
      || isFiniteInRange(model.temperature, Number.MIN_VALUE, Number.MAX_VALUE))
    && model.image_size === 512
    && model.num_classes === CLASS_COUNT;
}

function optionalNumberInRange(value, minimum, maximum) {
  return value === null || isFiniteInRange(value, minimum, maximum);
}

function optionalInteger(value) {
  return value === null || Number.isInteger(value);
}

function sameModel(left, right) {
  return MODEL_KEYS.every((key) => left[key] === right[key]);
}

function sameNodeAssessment(assessment, properties) {
  return CLASS_KEYS.slice(1).every((key) => assessment[key] === properties[key]);
}

function sameAssessments(left, right) {
  return Array.isArray(left)
    && left.length === right.length
    && left.every((item, index) => validClassAssessment(item)
      && CLASS_KEYS.every((key) => item[key] === right[index][key]));
}

function sameRecord(left, right) {
  return isRecord(left)
    && isRecord(right)
    && Object.keys(left).length === Object.keys(right).length
    && Object.keys(left).every((key) => Object.prototype.hasOwnProperty.call(right, key)
      && left[key] === right[key]);
}

function hasExactKeys(value, keys) {
  return isRecord(value)
    && Object.keys(value).length === keys.length
    && keys.every((key) => Object.prototype.hasOwnProperty.call(value, key));
}

function isRecord(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteInRange(value, minimum, maximum) {
  return typeof value === "number" && Number.isFinite(value)
    && value >= minimum && value <= maximum;
}

function isIntegerInRange(value, minimum, maximum) {
  return Number.isInteger(value) && value >= minimum && value <= maximum;
}

function expectedStatus(properties) {
  if (properties.prediction === "Positive") return "positive";
  return properties.probability > 0.3 ? "borderline" : "negative";
}

const graphValidation = Object.freeze({
  CLASS_COUNT,
  CLASS_KEYS,
  MODEL_ID,
  MODEL_KEYS,
  validModel,
  validateGraph,
});
if (typeof module !== "undefined" && module.exports) module.exports = graphValidation;
if (typeof window !== "undefined") window.IWSMedicalImageGraphValidation = graphValidation;
})();

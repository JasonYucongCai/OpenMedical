#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fmt;

use async_trait::async_trait;
use iws_agent_tools::{ReplayPolicy, ToolDescriptor, ToolFault, ToolProvider};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const TOOL_ID: &str = "medical_image.build_knowledge_graph";
pub const GRAPH_SCHEMA_VERSION: &str = "iws.medical_image.graph.v2";
pub const AGENT_HANDOFF_SCHEMA_VERSION: &str = "iws.medical_image.agent_handoff.v1";
pub const EXPECTED_CLASS_COUNT: usize = 14;
pub const MAX_INPUT_BYTES: usize = 64 * 1024;
const MAX_LABEL_BYTES: usize = 128;
const MAX_CHECKPOINT_NAME_BYTES: usize = 128;
const MAX_RISK_DETAIL_BYTES: usize = 1024;
const MAX_RISK_DETAILS: usize = 16;
const BORDERLINE_PROBABILITY: f64 = 0.3;
const MAX_RESULT_BYTES: usize = 64 * 1024;
pub const MODEL_ID: &str = "openmedical.convnext_tiny.v5";
pub const MODEL_NAME: &str = "OpenMedical ConvNeXt-Tiny v5";
const CRITICAL_LABELS: [&str; 4] = ["Pneumothorax", "Pneumonia", "Mass", "Edema"];

const DISCLAIMER: &str = "Research-only model output; not a diagnosis or clinical decision.";

#[derive(Clone, Debug, Deserialize)]
struct OpenMedicalAnalysis {
    health_index: f64,
    risk_level: RiskLevel,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    model: Option<ModelMetadata>,
    #[serde(default)]
    num_positive: Option<usize>,
    #[serde(default)]
    num_borderline: Option<usize>,
    #[serde(default)]
    positive_findings: Option<Vec<ClassAssessment>>,
    #[serde(default)]
    borderline_findings: Option<Vec<ClassAssessment>>,
    #[serde(default)]
    risk_details: Option<Vec<String>>,
    #[serde(default)]
    critical_missed: Option<Vec<ClassAssessment>>,
    #[serde(default)]
    high_conf_positives: Option<Vec<ClassAssessment>>,
    classes: Vec<ClassAssessment>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct ClassAssessment {
    label: String,
    probability: f64,
    threshold: f64,
    prediction: Prediction,
    pred_raw: u8,
    confidence: Confidence,
    severity_weight: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ModelMetadata {
    model_id: String,
    name: String,
    #[serde(default)]
    checkpoint_name: Option<String>,
    #[serde(default)]
    best_auc: Option<f64>,
    #[serde(default)]
    epoch: Option<i64>,
    #[serde(default)]
    stage: Option<i64>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    image_size: Option<usize>,
    #[serde(default)]
    num_classes: Option<usize>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
enum RiskLevel {
    Low,
    Medium,
    High,
}

impl fmt::Display for RiskLevel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
        })
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
enum Prediction {
    #[serde(rename = "Positive")]
    Positive,
    #[serde(rename = "Negative")]
    Negative,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
enum Confidence {
    High,
    Medium,
    Low,
    Negative,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum AssessmentStatus {
    Positive,
    Borderline,
    Negative,
}

impl AssessmentStatus {
    fn dot_color(self) -> &'static str {
        match self {
            Self::Positive => "#d96853",
            Self::Borderline => "#b87920",
            Self::Negative => "#6d8978",
        }
    }

    fn dot_fill(self) -> &'static str {
        match self {
            Self::Positive => "#fff0eb",
            Self::Borderline => "#fff5df",
            Self::Negative => "#edf4ee",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct GraphSource {
    project: &'static str,
    component: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct AnalysisSummary {
    health_index: f64,
    risk_level: RiskLevel,
    temperature: Option<f64>,
    class_count: usize,
    positive_count: usize,
    borderline_count: usize,
}

#[derive(Clone, Debug, Serialize)]
struct AnalysisHandoff {
    health_index: f64,
    temperature: Option<f64>,
    risk_level: RiskLevel,
    classes: Vec<ClassAssessment>,
    positive_findings: Vec<ClassAssessment>,
    borderline_findings: Vec<ClassAssessment>,
    num_positive: usize,
    num_borderline: usize,
    risk_details: Vec<String>,
    critical_missed: Vec<ClassAssessment>,
    high_conf_positives: Vec<ClassAssessment>,
}

#[derive(Clone, Debug, Serialize)]
struct AgentHandoff {
    schema_version: &'static str,
    model: ModelMetadata,
    analysis: AnalysisHandoff,
    disclaimer: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct GraphNode {
    id: String,
    kind: String,
    label: String,
    properties: Value,
}

#[derive(Clone, Debug, Serialize)]
struct GraphEdge {
    id: String,
    from: String,
    to: String,
    relation: String,
    properties: Value,
}

#[derive(Clone, Debug, Serialize)]
pub struct MedicalImageGraph {
    schema_version: &'static str,
    source: GraphSource,
    disclaimer: &'static str,
    model: ModelMetadata,
    analysis: AnalysisSummary,
    agent_handoff: AgentHandoff,
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphBuildError {
    message: String,
}

impl GraphBuildError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for GraphBuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for GraphBuildError {}

pub fn build_graph_from_json(input: &[u8]) -> Result<MedicalImageGraph, GraphBuildError> {
    if input.len() > MAX_INPUT_BYTES {
        return Err(GraphBuildError::new(format!(
            "input exceeds the {MAX_INPUT_BYTES}-byte limit"
        )));
    }

    let analysis: OpenMedicalAnalysis = serde_json::from_slice(input)
        .map_err(|error| GraphBuildError::new(format!("invalid OpenMedical JSON: {error}")))?;
    build_graph(analysis)
}

fn build_graph(analysis: OpenMedicalAnalysis) -> Result<MedicalImageGraph, GraphBuildError> {
    if !analysis.health_index.is_finite() || !(0.0..=100.0).contains(&analysis.health_index) {
        return Err(GraphBuildError::new(
            "health_index must be a finite number from 0 to 100",
        ));
    }
    if let Some(temperature) = analysis.temperature
        && (!temperature.is_finite() || temperature <= 0.0)
    {
        return Err(GraphBuildError::new(
            "temperature must be a finite number greater than 0",
        ));
    }
    if analysis.classes.len() != EXPECTED_CLASS_COUNT {
        return Err(GraphBuildError::new(format!(
            "expected {EXPECTED_CLASS_COUNT} OpenMedical class assessments, received {}",
            analysis.classes.len()
        )));
    }

    let mut labels = HashSet::with_capacity(analysis.classes.len());
    let mut positive_count = 0;
    let mut borderline_count = 0;
    for (index, class) in analysis.classes.iter().enumerate() {
        if class.label.trim().is_empty()
            || class.label.len() > MAX_LABEL_BYTES
            || class.label.trim() != class.label
            || class.label.chars().any(char::is_control)
        {
            return Err(GraphBuildError::new(format!(
                "class {} has an empty, oversized, padded, or control-character label",
                index + 1
            )));
        }
        if !labels.insert(class.label.as_str()) {
            return Err(GraphBuildError::new(format!(
                "duplicate class label: {}",
                class.label
            )));
        }
        validate_unit_interval("probability", class.probability, index)?;
        validate_unit_interval("threshold", class.threshold, index)?;
        validate_unit_interval("severity_weight", class.severity_weight, index)?;

        if class.pred_raw > 1 {
            return Err(GraphBuildError::new(format!(
                "class {} pred_raw must be 0 or 1",
                index + 1
            )));
        }
        let is_positive = class.pred_raw == 1;
        if is_positive != (class.prediction == Prediction::Positive) {
            return Err(GraphBuildError::new(format!(
                "class {} prediction and pred_raw disagree",
                index + 1
            )));
        }

        if is_positive {
            positive_count += 1;
        } else if class.probability > BORDERLINE_PROBABILITY {
            borderline_count += 1;
        }
    }

    if analysis
        .num_positive
        .is_some_and(|count| count != positive_count)
    {
        return Err(GraphBuildError::new(
            "num_positive does not match the class predictions",
        ));
    }
    if analysis
        .num_borderline
        .is_some_and(|count| count != borderline_count)
    {
        return Err(GraphBuildError::new(
            "num_borderline does not match the negative classes above 0.3 probability",
        ));
    }

    let positive_findings: Vec<ClassAssessment> = analysis
        .classes
        .iter()
        .filter(|class| class.prediction == Prediction::Positive)
        .cloned()
        .collect();
    let borderline_findings: Vec<ClassAssessment> = analysis
        .classes
        .iter()
        .filter(|class| {
            class.prediction == Prediction::Negative && class.probability > BORDERLINE_PROBABILITY
        })
        .cloned()
        .collect();
    let critical_missed: Vec<ClassAssessment> = analysis
        .classes
        .iter()
        .filter(|class| {
            class.prediction == Prediction::Negative
                && class.probability > BORDERLINE_PROBABILITY
                && CRITICAL_LABELS.contains(&class.label.as_str())
        })
        .cloned()
        .collect();
    let high_conf_positives: Vec<ClassAssessment> = analysis
        .classes
        .iter()
        .filter(|class| {
            class.prediction == Prediction::Positive
                && class.confidence == Confidence::High
                && CRITICAL_LABELS.contains(&class.label.as_str())
        })
        .cloned()
        .collect();
    let positive_findings = validate_optional_assessments(
        "positive_findings",
        analysis.positive_findings.as_deref(),
        &positive_findings,
    )?;
    let borderline_findings = validate_optional_assessments(
        "borderline_findings",
        analysis.borderline_findings.as_deref(),
        &borderline_findings,
    )?;
    let critical_missed = validate_optional_assessments(
        "critical_missed",
        analysis.critical_missed.as_deref(),
        &critical_missed,
    )?;
    let high_conf_positives = validate_optional_assessments(
        "high_conf_positives",
        analysis.high_conf_positives.as_deref(),
        &high_conf_positives,
    )?;
    let risk_details = validate_risk_details(analysis.risk_details.as_deref())?;
    let model = validate_model_metadata(analysis.model, analysis.temperature)?;

    let summary = AnalysisSummary {
        health_index: analysis.health_index,
        risk_level: analysis.risk_level,
        temperature: analysis.temperature,
        class_count: analysis.classes.len(),
        positive_count,
        borderline_count,
    };
    let agent_handoff = AgentHandoff {
        schema_version: AGENT_HANDOFF_SCHEMA_VERSION,
        model: model.clone(),
        analysis: AnalysisHandoff {
            health_index: analysis.health_index,
            temperature: analysis.temperature,
            risk_level: analysis.risk_level,
            classes: analysis.classes.clone(),
            positive_findings,
            borderline_findings,
            num_positive: positive_count,
            num_borderline: borderline_count,
            risk_details,
            critical_missed,
            high_conf_positives,
        },
        disclaimer: DISCLAIMER,
    };
    let analysis_properties = serde_json::to_value(&summary)
        .map_err(|_| GraphBuildError::new("could not serialize the analysis summary"))?;

    let analysis_node_id = "analysis-1".to_owned();
    let mut nodes = Vec::with_capacity(EXPECTED_CLASS_COUNT + 1);
    nodes.push(GraphNode {
        id: analysis_node_id.clone(),
        kind: "analysis".to_owned(),
        label: "Chest X-ray model assessment".to_owned(),
        properties: analysis_properties,
    });

    let mut edges = Vec::with_capacity(EXPECTED_CLASS_COUNT);
    for (index, class) in analysis.classes.iter().enumerate() {
        let status = if class.prediction == Prediction::Positive {
            AssessmentStatus::Positive
        } else if class.probability > BORDERLINE_PROBABILITY {
            AssessmentStatus::Borderline
        } else {
            AssessmentStatus::Negative
        };
        let properties = serde_json::to_value(FindingProperties {
            probability: class.probability,
            threshold: class.threshold,
            prediction: class.prediction,
            pred_raw: class.pred_raw,
            confidence: class.confidence,
            severity_weight: class.severity_weight,
            status,
        })
        .map_err(|_| GraphBuildError::new("could not serialize a class assessment"))?;
        let finding_id = format!("finding-{:02}", index + 1);

        nodes.push(GraphNode {
            id: finding_id.clone(),
            kind: "finding".to_owned(),
            label: class.label.clone(),
            properties: properties.clone(),
        });
        edges.push(GraphEdge {
            id: format!("assesses-{:02}", index + 1),
            from: analysis_node_id.clone(),
            to: finding_id,
            relation: "assesses".to_owned(),
            properties,
        });
    }

    Ok(MedicalImageGraph {
        schema_version: GRAPH_SCHEMA_VERSION,
        source: GraphSource {
            project: "OpenMedical",
            component: "tools.CTAnalysisTool.run",
        },
        disclaimer: DISCLAIMER,
        model,
        analysis: summary,
        agent_handoff,
        nodes,
        edges,
    })
}

fn validate_optional_assessments(
    field: &str,
    supplied: Option<&[ClassAssessment]>,
    expected: &[ClassAssessment],
) -> Result<Vec<ClassAssessment>, GraphBuildError> {
    if let Some(supplied) = supplied {
        if supplied != expected {
            return Err(GraphBuildError::new(format!(
                "{field} does not match the per-class model predictions"
            )));
        }
        return Ok(supplied.to_vec());
    }
    Ok(expected.to_vec())
}

fn validate_risk_details(details: Option<&[String]>) -> Result<Vec<String>, GraphBuildError> {
    let Some(details) = details else {
        return Ok(Vec::new());
    };
    if details.len() > MAX_RISK_DETAILS
        || details.iter().any(|detail| {
            detail.is_empty()
                || detail.len() > MAX_RISK_DETAIL_BYTES
                || detail.chars().any(char::is_control)
        })
    {
        return Err(GraphBuildError::new("risk_details contains invalid text"));
    }
    Ok(details.to_vec())
}

fn validate_model_metadata(
    model: Option<ModelMetadata>,
    analysis_temperature: Option<f64>,
) -> Result<ModelMetadata, GraphBuildError> {
    let mut model = model.unwrap_or_else(|| ModelMetadata {
        model_id: MODEL_ID.to_owned(),
        name: MODEL_NAME.to_owned(),
        checkpoint_name: None,
        best_auc: None,
        epoch: None,
        stage: None,
        device: None,
        temperature: analysis_temperature,
        image_size: Some(512),
        num_classes: Some(EXPECTED_CLASS_COUNT),
    });

    if model.model_id != MODEL_ID || model.name != MODEL_NAME {
        return Err(GraphBuildError::new(
            "only the OpenMedical ConvNeXt-Tiny v5 model is supported",
        ));
    }
    if model.name.is_empty() || model.name.len() > MAX_LABEL_BYTES {
        return Err(GraphBuildError::new("model name is invalid"));
    }
    if let Some(checkpoint_name) = &model.checkpoint_name
        && (checkpoint_name.is_empty()
            || checkpoint_name.len() > MAX_CHECKPOINT_NAME_BYTES
            || checkpoint_name.contains(['\\', '/'])
            || checkpoint_name.chars().any(char::is_control))
    {
        return Err(GraphBuildError::new(
            "checkpoint_name must be a basename without path information",
        ));
    }
    if let Some(best_auc) = model.best_auc
        && (!best_auc.is_finite() || !(0.0..=1.0).contains(&best_auc))
    {
        return Err(GraphBuildError::new(
            "model best_auc must be a finite number from 0 to 1",
        ));
    }
    if let Some(device) = &model.device
        && (device.is_empty() || device.len() > 32 || device.chars().any(char::is_control))
    {
        return Err(GraphBuildError::new("model device metadata is invalid"));
    }
    if let Some(temperature) = model.temperature
        && (!temperature.is_finite() || temperature <= 0.0)
    {
        return Err(GraphBuildError::new(
            "model temperature must be a finite number greater than 0",
        ));
    }
    if model.image_size.is_some_and(|size| size != 512)
        || model
            .num_classes
            .is_some_and(|count| count != EXPECTED_CLASS_COUNT)
    {
        return Err(GraphBuildError::new(
            "model image_size or num_classes does not match the supported model",
        ));
    }
    model.temperature = model.temperature.or(analysis_temperature);
    model.image_size = Some(512);
    model.num_classes = Some(EXPECTED_CLASS_COUNT);
    Ok(model)
}

fn validate_unit_interval(
    field: &str,
    value: f64,
    class_index: usize,
) -> Result<(), GraphBuildError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(GraphBuildError::new(format!(
            "class {} {field} must be a finite number from 0 to 1",
            class_index + 1
        )));
    }
    Ok(())
}

#[derive(Serialize)]
struct FindingProperties {
    probability: f64,
    threshold: f64,
    prediction: Prediction,
    pred_raw: u8,
    confidence: Confidence,
    severity_weight: f64,
    status: AssessmentStatus,
}

pub fn to_graphviz_dot(graph: &MedicalImageGraph) -> String {
    use fmt::Write as _;

    let mut dot = String::from(
        "digraph MedicalImageAssessment {\n\
         \x20  rankdir=LR;\n\
         \x20  graph [bgcolor=\"#fbfcfa\", fontname=\"IBM Plex Sans\", labelloc=\"t\", \
         label=\"IWS Medical Image Graph\"];\n\
         \x20  node [shape=box, style=\"rounded,filled\", fontname=\"IBM Plex Sans\", \
         color=\"#dce5de\"];\n\
         \x20  edge [fontname=\"IBM Plex Sans\", fontsize=9, color=\"#9eaca2\"];\n",
    );

    for node in &graph.nodes {
        if node.kind == "analysis" {
            let label = format!(
                "{}\\nHealth Index: {:.1}\\nRisk: {}",
                node.label, graph.analysis.health_index, graph.analysis.risk_level
            );
            let _ = writeln!(
                dot,
                "  \"{}\" [label=\"{}\", fillcolor=\"#e0f2e7\", color=\"#176657\"];",
                escape_dot(&node.id),
                escape_dot(&label)
            );
            continue;
        }

        let status = node
            .properties
            .get("status")
            .and_then(Value::as_str)
            .and_then(AssessmentStatus::from_str)
            .unwrap_or(AssessmentStatus::Negative);
        let confidence = node
            .properties
            .get("confidence")
            .and_then(Value::as_str)
            .unwrap_or("UNKNOWN");
        let probability = node
            .properties
            .get("probability")
            .and_then(Value::as_f64)
            .unwrap_or_default();
        let prediction = node
            .properties
            .get("prediction")
            .and_then(Value::as_str)
            .unwrap_or("Unknown");
        let label = format!(
            "{}\\n{} | {}\\nProbability: {:.4}",
            node.label, prediction, confidence, probability
        );
        let _ = writeln!(
            dot,
            "  \"{}\" [label=\"{}\", fillcolor=\"{}\", color=\"{}\"];",
            escape_dot(&node.id),
            escape_dot(&label),
            status.dot_fill(),
            status.dot_color()
        );
    }

    for edge in &graph.edges {
        let status = edge
            .properties
            .get("status")
            .and_then(Value::as_str)
            .and_then(AssessmentStatus::from_str)
            .unwrap_or(AssessmentStatus::Negative);
        let _ = writeln!(
            dot,
            "  \"{}\" -> \"{}\" [label=\"{}\", color=\"{}\"];",
            escape_dot(&edge.from),
            escape_dot(&edge.to),
            escape_dot(&edge.relation),
            status.dot_color()
        );
    }
    dot.push_str("}\n");
    dot
}

impl AssessmentStatus {
    fn from_str(value: &str) -> Option<Self> {
        match value {
            "positive" => Some(Self::Positive),
            "borderline" => Some(Self::Borderline),
            "negative" => Some(Self::Negative),
            _ => None,
        }
    }
}

fn escape_dot(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            character if character.is_control() => escaped.push(' '),
            character => escaped.push(character),
        }
    }
    escaped
}

pub struct MedicalImageGraphTools {
    descriptors: Vec<ToolDescriptor>,
}

impl MedicalImageGraphTools {
    pub fn new() -> Self {
        Self {
            descriptors: vec![ToolDescriptor {
                tool_id: TOOL_ID.to_owned(),
                version: "2".to_owned(),
                description: concat!(
                    "Convert an OpenMedical CTAnalysisTool result into a graph of the ",
                    "source model's per-class assessments. Does not diagnose or infer ",
                    "clinical or causal relationships."
                )
                .to_owned(),
                request_schema: request_schema(),
                result_schema: result_schema(),
                authority_scope: "medical_image:read_analysis".to_owned(),
                replay_policy: ReplayPolicy::Idempotent,
            }],
        }
    }
}

impl Default for MedicalImageGraphTools {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolProvider for MedicalImageGraphTools {
    fn descriptors(&self) -> &[ToolDescriptor] {
        &self.descriptors
    }

    async fn invoke(&self, tool_id: &str, request: Value) -> Result<Value, ToolFault> {
        if tool_id != TOOL_ID {
            return Err(ToolFault::NotFound);
        }

        let encoded_request =
            serde_json::to_vec(&request).map_err(|_| ToolFault::InvalidRequest)?;
        if encoded_request.len() > MAX_INPUT_BYTES {
            return Err(ToolFault::LimitExceeded);
        }
        let request = request.as_object().ok_or(ToolFault::InvalidRequest)?;
        if request.len() != 1 {
            return Err(ToolFault::InvalidRequest);
        }
        let analysis: OpenMedicalAnalysis = serde_json::from_value(
            request
                .get("analysis")
                .cloned()
                .ok_or(ToolFault::InvalidRequest)?,
        )
        .map_err(|_| ToolFault::InvalidRequest)?;
        let graph = build_graph(analysis).map_err(|_| ToolFault::InvalidRequest)?;
        let result = serde_json::to_value(graph).map_err(|_| ToolFault::InvalidResult)?;
        if serde_json::to_vec(&result)
            .map_err(|_| ToolFault::InvalidResult)?
            .len()
            > MAX_RESULT_BYTES
        {
            return Err(ToolFault::LimitExceeded);
        }
        Ok(result)
    }
}

fn class_schema() -> Value {
    json!({
        "type": "object",
        "required": [
            "label", "probability", "threshold", "prediction",
            "pred_raw", "confidence", "severity_weight"
        ],
        "properties": {
            "label": {"type": "string", "minLength": 1, "maxLength": MAX_LABEL_BYTES},
            "probability": {"type": "number", "minimum": 0, "maximum": 1},
            "threshold": {"type": "number", "minimum": 0, "maximum": 1},
            "prediction": {"enum": ["Positive", "Negative"]},
            "pred_raw": {"enum": [0, 1]},
            "confidence": {"enum": ["HIGH", "MEDIUM", "LOW", "NEGATIVE"]},
            "severity_weight": {"type": "number", "minimum": 0, "maximum": 1}
        }
    })
}

fn class_array_schema(min_items: usize, max_items: usize) -> Value {
    json!({
        "type": "array",
        "minItems": min_items,
        "maxItems": max_items,
        "items": class_schema()
    })
}

fn model_schema() -> Value {
    json!({
        "type": "object",
        "required": [
            "model_id", "name", "checkpoint_name", "best_auc", "epoch",
            "stage", "device", "temperature", "image_size", "num_classes"
        ],
        "properties": {
            "model_id": {"const": MODEL_ID},
            "name": {"const": MODEL_NAME},
            "checkpoint_name": {
                "type": ["string", "null"],
                "maxLength": MAX_CHECKPOINT_NAME_BYTES
            },
            "best_auc": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
            "epoch": {"type": ["integer", "null"]},
            "stage": {"type": ["integer", "null"]},
            "device": {"type": ["string", "null"], "maxLength": 32},
            "temperature": {"type": ["number", "null"], "exclusiveMinimum": 0},
            "image_size": {"enum": [512, null]},
            "num_classes": {"enum": [EXPECTED_CLASS_COUNT, null]}
        },
        "additionalProperties": false
    })
}

fn request_schema() -> Value {
    json!({
        "type": "object",
        "required": ["analysis"],
        "properties": {
            "analysis": {
                "type": "object",
                "required": ["health_index", "risk_level", "classes"],
                "properties": {
                    "health_index": {"type": "number", "minimum": 0, "maximum": 100},
                    "risk_level": {"enum": ["LOW", "MEDIUM", "HIGH"]},
                    "temperature": {"type": ["number", "null"], "exclusiveMinimum": 0},
                    "num_positive": {"type": "integer", "minimum": 0},
                    "num_borderline": {"type": "integer", "minimum": 0},
                    "model": model_schema(),
                    "classes": class_array_schema(EXPECTED_CLASS_COUNT, EXPECTED_CLASS_COUNT),
                    "positive_findings": class_array_schema(0, EXPECTED_CLASS_COUNT),
                    "borderline_findings": class_array_schema(0, EXPECTED_CLASS_COUNT),
                    "critical_missed": class_array_schema(0, EXPECTED_CLASS_COUNT),
                    "high_conf_positives": class_array_schema(0, EXPECTED_CLASS_COUNT),
                    "risk_details": {
                        "type": "array",
                        "maxItems": MAX_RISK_DETAILS,
                        "items": {"type": "string", "minLength": 1, "maxLength": MAX_RISK_DETAIL_BYTES}
                    }
                }
            }
        },
        "additionalProperties": false
    })
}

fn result_schema() -> Value {
    json!({
        "type": "object",
        "required": [
            "schema_version", "source", "disclaimer", "model",
            "analysis", "agent_handoff", "nodes", "edges"
        ],
        "properties": {
            "schema_version": {"const": GRAPH_SCHEMA_VERSION},
            "source": {
                "type": "object",
                "required": ["project", "component"],
                "properties": {
                    "project": {"const": "OpenMedical"},
                    "component": {"const": "tools.CTAnalysisTool.run"}
                },
                "additionalProperties": false
            },
            "disclaimer": {"type": "string"},
            "model": model_schema(),
            "analysis": {
                "type": "object",
                "required": [
                    "health_index", "risk_level", "temperature",
                    "class_count", "positive_count", "borderline_count"
                ],
                "properties": {
                    "health_index": {"type": "number", "minimum": 0, "maximum": 100},
                    "risk_level": {"enum": ["LOW", "MEDIUM", "HIGH"]},
                    "temperature": {"type": ["number", "null"]},
                    "class_count": {"const": EXPECTED_CLASS_COUNT},
                    "positive_count": {"type": "integer", "minimum": 0},
                    "borderline_count": {"type": "integer", "minimum": 0}
                },
                "additionalProperties": false
            },
            "agent_handoff": {
                "type": "object",
                "required": ["schema_version", "model", "analysis", "disclaimer"],
                "properties": {
                    "schema_version": {"const": AGENT_HANDOFF_SCHEMA_VERSION},
                    "model": model_schema(),
                    "analysis": {
                        "type": "object",
                        "required": [
                            "health_index", "temperature", "risk_level", "classes",
                            "positive_findings", "borderline_findings", "num_positive",
                            "num_borderline", "risk_details", "critical_missed",
                            "high_conf_positives"
                        ],
                        "properties": {
                            "health_index": {"type": "number", "minimum": 0, "maximum": 100},
                            "temperature": {"type": ["number", "null"], "exclusiveMinimum": 0},
                            "risk_level": {"enum": ["LOW", "MEDIUM", "HIGH"]},
                            "classes": class_array_schema(EXPECTED_CLASS_COUNT, EXPECTED_CLASS_COUNT),
                            "positive_findings": class_array_schema(0, EXPECTED_CLASS_COUNT),
                            "borderline_findings": class_array_schema(0, EXPECTED_CLASS_COUNT),
                            "num_positive": {"type": "integer", "minimum": 0, "maximum": EXPECTED_CLASS_COUNT},
                            "num_borderline": {"type": "integer", "minimum": 0, "maximum": EXPECTED_CLASS_COUNT},
                            "risk_details": {
                                "type": "array",
                                "maxItems": MAX_RISK_DETAILS,
                                "items": {"type": "string", "minLength": 1, "maxLength": MAX_RISK_DETAIL_BYTES}
                            },
                            "critical_missed": class_array_schema(0, EXPECTED_CLASS_COUNT),
                            "high_conf_positives": class_array_schema(0, EXPECTED_CLASS_COUNT)
                        },
                        "additionalProperties": false
                    },
                    "disclaimer": {"type": "string"}
                },
                "additionalProperties": false
            },
            "nodes": {
                "type": "array",
                "minItems": EXPECTED_CLASS_COUNT + 1,
                "maxItems": EXPECTED_CLASS_COUNT + 1,
                "items": {
                    "type": "object",
                    "required": ["id", "kind", "label", "properties"],
                    "properties": {
                        "id": {"type": "string"},
                        "kind": {"enum": ["analysis", "finding"]},
                        "label": {"type": "string"},
                        "properties": {"type": "object"}
                    },
                    "additionalProperties": false
                }
            },
            "edges": {
                "type": "array",
                "minItems": EXPECTED_CLASS_COUNT,
                "maxItems": EXPECTED_CLASS_COUNT,
                "items": {
                    "type": "object",
                    "required": ["id", "from", "to", "relation", "properties"],
                    "properties": {
                        "id": {"type": "string"},
                        "from": {"type": "string"},
                        "to": {"type": "string"},
                        "relation": {"const": "assesses"},
                        "properties": {"type": "object"}
                    },
                    "additionalProperties": false
                }
            }
        },
        "additionalProperties": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const LABELS: [&str; EXPECTED_CLASS_COUNT] = [
        "Atelectasis",
        "Cardiomegaly",
        "Consolidation",
        "Edema",
        "Effusion",
        "Emphysema",
        "Fibrosis",
        "Hernia",
        "Infiltration",
        "Mass",
        "Nodule",
        "Pleural_Thickening",
        "Pneumonia",
        "Pneumothorax",
    ];

    fn analysis_json() -> Value {
        let classes: Vec<Value> = LABELS
            .iter()
            .enumerate()
            .map(|(index, label)| {
                let (probability, threshold, prediction, pred_raw, confidence) = match index {
                    0 => (0.91, 0.20, "Positive", 1, "HIGH"),
                    1 => (0.35, 0.50, "Negative", 0, "NEGATIVE"),
                    _ => (0.10, 0.20, "Negative", 0, "NEGATIVE"),
                };
                json!({
                    "label": label,
                    "probability": probability,
                    "threshold": threshold,
                    "prediction": prediction,
                    "pred_raw": pred_raw,
                    "confidence": confidence,
                    "severity_weight": 0.3 + index as f64 * 0.05
                })
            })
            .collect();
        let positive_findings: Vec<Value> = classes
            .iter()
            .filter(|class| class["pred_raw"] == 1)
            .cloned()
            .collect();
        let borderline_findings: Vec<Value> = classes
            .iter()
            .filter(|class| {
                class["pred_raw"] == 0 && class["probability"].as_f64().is_some_and(|p| p > 0.3)
            })
            .cloned()
            .collect();
        json!({
            "health_index": 84.2,
            "temperature": 0.7,
            "risk_level": "LOW",
            "num_positive": 1,
            "num_borderline": 1,
            "classes": classes,
            "positive_findings": positive_findings,
            "borderline_findings": borderline_findings,
            "risk_details": [],
            "critical_missed": [],
            "high_conf_positives": [],
            "model": {
                "model_id": MODEL_ID,
                "name": MODEL_NAME,
                "checkpoint_name": "v5_stage2_latest.pth",
                "best_auc": 0.806,
                "epoch": 16,
                "stage": 2,
                "device": "cpu",
                "temperature": 0.7,
                "image_size": 512,
                "num_classes": 14
            },
            "image_path": "C:\\synthetic\\not-a-patient-image.png",
            "patient_id": "synthetic-fixture-only"
        })
    }

    fn graph_from_json(value: &Value) -> Result<MedicalImageGraph, GraphBuildError> {
        build_graph_from_json(&serde_json::to_vec(value).expect("fixture should serialize"))
    }

    #[test]
    fn maps_openmedical_result_to_a_provenance_limited_graph() {
        let graph = graph_from_json(&analysis_json()).expect("fixture should be valid");

        assert_eq!(graph.schema_version, GRAPH_SCHEMA_VERSION);
        assert_eq!(graph.nodes.len(), EXPECTED_CLASS_COUNT + 1);
        assert_eq!(graph.edges.len(), EXPECTED_CLASS_COUNT);
        assert_eq!(graph.analysis.positive_count, 1);
        assert_eq!(graph.analysis.borderline_count, 1);
        assert_eq!(graph.nodes[1].label, "Atelectasis");
        assert_eq!(graph.nodes[1].properties["status"], "positive");
        assert_eq!(graph.nodes[2].properties["status"], "borderline");
        assert_eq!(graph.edges[0].relation, "assesses");

        let output = serde_json::to_string(&graph).expect("graph should serialize");
        let output_value = serde_json::to_value(&graph).expect("graph should serialize");
        assert_eq!(
            output_value["agent_handoff"]["schema_version"],
            AGENT_HANDOFF_SCHEMA_VERSION
        );
        assert_eq!(
            output_value["agent_handoff"]["analysis"]["classes"]
                .as_array()
                .expect("handoff classes should be present")
                .len(),
            EXPECTED_CLASS_COUNT
        );
        assert_eq!(
            output_value["agent_handoff"]["analysis"]["positive_findings"]
                .as_array()
                .expect("positive findings should be present")
                .len(),
            1
        );
        assert_eq!(
            output_value["agent_handoff"]["analysis"]["borderline_findings"]
                .as_array()
                .expect("borderline findings should be present")
                .len(),
            1
        );
        assert_eq!(output_value["agent_handoff"]["model"]["model_id"], MODEL_ID);
        assert_eq!(
            output_value["model"]["checkpoint_name"],
            "v5_stage2_latest.pth"
        );
        assert!(!output.contains("synthetic-fixture-only"));
        assert!(!output.contains("not-a-patient-image"));
        assert!(!output.contains("image_path"));
        assert!(!output.contains("patient_id"));
        assert!(output.contains("not a diagnosis"));
    }

    #[test]
    fn preserves_risk_context_for_the_external_agent_handoff() {
        let mut input = analysis_json();
        let mut missed = input["classes"][13].clone();
        missed["probability"] = json!(0.35);
        missed["threshold"] = json!(0.50);
        input["classes"][13] = missed.clone();
        input["risk_level"] = json!("HIGH");
        input["num_borderline"] = json!(2);
        input["borderline_findings"]
            .as_array_mut()
            .expect("borderline findings should be an array")
            .push(missed.clone());
        input["critical_missed"] = json!([missed]);
        input["risk_details"] = json!(["CRITICAL: Possible missed finding(s): Pneumothorax"]);

        let graph = graph_from_json(&input).expect("complete source result should be valid");
        let output = serde_json::to_value(graph).expect("graph should serialize");
        let handoff = &output["agent_handoff"]["analysis"];

        assert_eq!(handoff["risk_level"], "HIGH");
        assert_eq!(handoff["num_borderline"], 2);
        assert_eq!(
            handoff["risk_details"][0],
            "CRITICAL: Possible missed finding(s): Pneumothorax"
        );
        assert_eq!(handoff["critical_missed"][0]["label"], "Pneumothorax");
    }

    #[test]
    fn rejects_wrong_class_count_and_duplicate_labels() {
        let mut missing_class = analysis_json();
        missing_class["classes"]
            .as_array_mut()
            .expect("classes should be an array")
            .pop();
        let error = graph_from_json(&missing_class).expect_err("missing class must fail");
        assert!(error.to_string().contains("expected 14"));

        let mut duplicate_label = analysis_json();
        let first_label = duplicate_label["classes"][0]["label"].clone();
        duplicate_label["classes"][1]["label"] = first_label;
        let error = graph_from_json(&duplicate_label).expect_err("duplicate must fail");
        assert!(error.to_string().contains("duplicate class label"));
    }

    #[test]
    fn rejects_inconsistent_counts_predictions_and_numeric_ranges() {
        let mut wrong_count = analysis_json();
        wrong_count["num_positive"] = json!(2);
        assert!(
            graph_from_json(&wrong_count)
                .expect_err("count mismatch must fail")
                .to_string()
                .contains("num_positive")
        );

        let mut wrong_prediction = analysis_json();
        wrong_prediction["classes"][0]["pred_raw"] = json!(0);
        assert!(
            graph_from_json(&wrong_prediction)
                .expect_err("prediction mismatch must fail")
                .to_string()
                .contains("prediction and pred_raw disagree")
        );

        let mut out_of_range = analysis_json();
        out_of_range["classes"][0]["probability"] = json!(1.01);
        assert!(
            graph_from_json(&out_of_range)
                .expect_err("invalid probability must fail")
                .to_string()
                .contains("probability")
        );
    }

    #[test]
    fn graphviz_output_escapes_source_labels() {
        let mut input = analysis_json();
        let label = json!("Mass \"left\"");
        input["classes"][0]["label"] = label.clone();
        input["positive_findings"][0]["label"] = label;
        let graph = graph_from_json(&input).expect("quoted label should be valid");
        let dot = to_graphviz_dot(&graph);
        assert!(dot.contains("Mass \\\"left\\\""));
        assert!(dot.contains("\"analysis-1\" -> \"finding-01\""));
    }

    #[tokio::test]
    async fn exposes_a_bounded_idempotent_iws_tool_provider() {
        let provider = MedicalImageGraphTools::new();
        let descriptor = &provider.descriptors()[0];

        assert_eq!(descriptor.tool_id, TOOL_ID);
        assert_eq!(descriptor.replay_policy, ReplayPolicy::Idempotent);
        assert_eq!(descriptor.authority_scope, "medical_image:read_analysis");
        assert_eq!(
            descriptor.result_schema["properties"]["agent_handoff"]["properties"]["schema_version"]
                ["const"],
            AGENT_HANDOFF_SCHEMA_VERSION
        );

        let result = provider
            .invoke(TOOL_ID, json!({"analysis": analysis_json()}))
            .await
            .expect("valid analysis should build a graph");
        assert_eq!(result["schema_version"], GRAPH_SCHEMA_VERSION);
        assert_eq!(
            result["agent_handoff"]["schema_version"],
            AGENT_HANDOFF_SCHEMA_VERSION
        );
        assert_eq!(
            result["nodes"]
                .as_array()
                .expect("nodes should be an array")
                .len(),
            EXPECTED_CLASS_COUNT + 1
        );
        assert_eq!(
            provider.invoke("other.tool", json!({})).await,
            Err(ToolFault::NotFound)
        );
    }

    #[test]
    fn request_schema_excludes_zero_temperature() {
        let provider = MedicalImageGraphTools::new();
        let schema = &provider.descriptors()[0].request_schema;
        let temperature_schema = &schema["properties"]["analysis"]["properties"]["temperature"];
        assert_eq!(temperature_schema["type"], json!(["number", "null"]));
        assert_eq!(temperature_schema["exclusiveMinimum"], json!(0));
        assert!(temperature_schema.get("minimum").is_none());
    }

    #[tokio::test]
    async fn provider_rejects_zero_temperature() {
        let provider = MedicalImageGraphTools::new();
        let mut analysis = analysis_json();
        analysis["temperature"] = json!(0.0);

        assert_eq!(
            provider
                .invoke(TOOL_ID, json!({"analysis": analysis}))
                .await,
            Err(ToolFault::InvalidRequest)
        );
    }
}

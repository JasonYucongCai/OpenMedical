"use strict";

const {
  CLASS_COUNT,
  CLASS_KEYS,
  MODEL_ID,
  MODEL_KEYS,
  validModel,
  validateGraph,
} = window.IWSMedicalImageGraphValidation;
const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
const MAX_GRAPH_BYTES = 512 * 1024;
const SVG_NS = "http://www.w3.org/2000/svg";

const ui = {
  backendStatus: document.getElementById("backend-status"),
  modelSelect: document.getElementById("model-select"),
  checkpointPath: document.getElementById("checkpoint-path"),
  imageFile: document.getElementById("image-file"),
  chooseImage: document.getElementById("choose-image"),
  imageState: document.getElementById("image-state"),
  imagePreview: document.getElementById("image-preview"),
  imagePreviewWrap: document.getElementById("image-preview-wrap"),
  clearImage: document.getElementById("clear-image"),
  loadModelButton: document.getElementById("load-model-button"),
  analyzeButton: document.getElementById("analyze-button"),
  runState: document.getElementById("run-state"),
  graphFile: document.getElementById("graph-file"),
  clearResults: document.getElementById("clear-results"),
  liveStatus: document.getElementById("live-status"),
  results: document.getElementById("results"),
  healthIndex: document.getElementById("health-index"),
  healthIndexMeter: document.getElementById("health-index-meter"),
  riskLevel: document.getElementById("risk-level"),
  riskSummaryCard: document.getElementById("risk-summary-card"),
  positiveCount: document.getElementById("positive-count"),
  borderlineCount: document.getElementById("borderline-count"),
  modelFacts: document.getElementById("model-facts"),
  riskPanel: document.getElementById("risk-panel"),
  riskDetails: document.getElementById("risk-details"),
  keyFindings: document.getElementById("key-findings"),
  keyFindingCount: document.getElementById("key-finding-count"),
  classSearch: document.getElementById("class-search"),
  statusFilter: document.getElementById("status-filter"),
  findingsBody: document.getElementById("findings-body"),
  classCount: document.getElementById("class-count"),
  emptyFilter: document.getElementById("empty-filter"),
  graphCount: document.getElementById("graph-count"),
  graphSvg: document.getElementById("graph-svg"),
  selectionKind: document.getElementById("selection-kind"),
  detailsTitle: document.getElementById("details-title"),
  detailsDescription: document.getElementById("details-description"),
  detailsFacts: document.getElementById("details-facts"),
  modelStateLabel: document.getElementById("model-state-label"),
  modelStateCopy: document.getElementById("model-state-copy"),
  copyHandoff: document.getElementById("copy-handoff"),
  downloadHandoff: document.getElementById("download-handoff"),
  handoffStatus: document.getElementById("handoff-status"),
  handoffPreview: document.getElementById("handoff-preview"),
};

const STATUS_STYLES = {
  positive: { stroke: "#d96853", fill: "#fff0eb", text: "#a14536" },
  borderline: { stroke: "#b87920", fill: "#fff5df", text: "#855d12" },
  negative: { stroke: "#6d8978", fill: "#edf4ee", text: "#476256" },
};

let activeGraph = null;
let selectedNodeId = null;
let selectedImage = null;
let previewUrl = null;
let interpreterConfigured = false;
let modelLoaded = false;
let loadedCheckpointKey = null;
let loadedModelMetadata = null;
let busy = false;

ui.imageFile.addEventListener("change", () => {
  const [file] = ui.imageFile.files ?? [];
  selectImage(file ?? null);
});
ui.chooseImage.addEventListener("click", () => ui.imageFile.click());
ui.clearImage.addEventListener("click", () => selectImage(null));
ui.loadModelButton.addEventListener("click", () => void loadModel());
ui.analyzeButton.addEventListener("click", () => void runAnalysis());
ui.checkpointPath.addEventListener("input", checkpointSelectionChanged);
ui.graphFile.addEventListener("change", () => {
  const [file] = ui.graphFile.files ?? [];
  if (file) void importGraphFile(file);
});
ui.clearResults.addEventListener("click", clearResults);
ui.classSearch.addEventListener("input", renderFindingsTable);
ui.statusFilter.addEventListener("change", renderFindingsTable);
ui.copyHandoff.addEventListener("click", () => void copyAgentHandoff());
ui.downloadHandoff.addEventListener("click", downloadAgentHandoff);

void initializeBackend();
updateAnalyzeButton();

async function initializeBackend() {
  if (window.location.protocol === "file:") {
    setBackendState(false, "Start the Rust UI service to run local inference.");
    setRunState("Open this page through the Rust `--serve` command to analyze images.", "");
    return;
  }

  try {
    const response = await fetch("/api/models", { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok || !isRecord(payload)) {
      throw new Error(payload?.error || "Local inference service returned an invalid response.");
    }

    populateModels(payload.models);
    interpreterConfigured = payload.interpreter_configured === true;
    modelLoaded = payload.model_loaded === true;
    if (interpreterConfigured) {
      setBackendState(true, "Local Rust service");
      if (modelLoaded && validModel(payload.model)) {
        loadedModelMetadata = payload.model;
        loadedCheckpointKey = payload.loaded_checkpoint_is_default === true ? "" : null;
        renderLoadedModel(payload.model);
        if (loadedCheckpointKey === null) {
          ui.modelStateLabel.textContent = "PATH NEEDED";
          ui.modelStateCopy.textContent = "The model remains loaded in the local worker. Re-enter its checkpoint path and click Load Model to confirm it; the path is not returned by the service.";
          setRunState("The model is loaded, but re-enter the local checkpoint path and click Load Model before analysis.", "ready");
        } else {
          setRunState("The model is loaded in the local worker. Select an image to run analysis.", "ready");
        }
      } else {
        modelLoaded = false;
        loadedCheckpointKey = null;
        loadedModelMetadata = null;
        ui.modelStateLabel.textContent = "NOT LOADED";
        ui.modelStateCopy.textContent = "The interpreter path exists; Load Model will verify PyTorch, OpenMedical imports, and the checkpoint.";
        setRunState(typeof payload.message === "string" ? payload.message : "Load the model before analysis.", "ready");
      }
    } else {
      modelLoaded = false;
      loadedCheckpointKey = null;
      loadedModelMetadata = null;
      const message = typeof payload.message === "string"
        ? payload.message
        : "The local Python interpreter is not configured.";
      setBackendState(false, "Inference unavailable");
      setRunState(message, "error");
      ui.modelStateLabel.textContent = "UNAVAILABLE";
      ui.modelStateCopy.textContent = message;
    }
  } catch (error) {
    interpreterConfigured = false;
    modelLoaded = false;
    loadedCheckpointKey = null;
    loadedModelMetadata = null;
    setBackendState(false, "Local service unavailable");
    setRunState(error instanceof Error ? error.message : "Could not connect to the Rust service.", "error");
    ui.modelStateLabel.textContent = "OFFLINE";
    ui.modelStateCopy.textContent = "Graph JSON import remains available; start the Rust service for image inference.";
  }
  updateAnalyzeButton();
}

function populateModels(models) {
  if (!Array.isArray(models) || !models.some((model) => isRecord(model) && model.model_id === MODEL_ID)) {
    throw new Error("The Rust service did not advertise the supported OpenMedical model.");
  }
  const supported = models.filter((model) => model.model_id === MODEL_ID);
  ui.modelSelect.replaceChildren();
  for (const model of supported) {
    const option = document.createElement("option");
    option.value = model.model_id;
    option.textContent = `${model.name} | ${model.class_count} classes`;
    ui.modelSelect.append(option);
  }
}

function setBackendState(ready, text) {
  ui.backendStatus.classList.toggle("is-ready", ready);
  ui.backendStatus.classList.toggle("is-offline", !ready);
  ui.backendStatus.textContent = text;
  const dot = document.createElement("span");
  dot.className = `status-dot ${ready ? "" : "status-dot-error"}`;
  dot.setAttribute("aria-hidden", "true");
  ui.backendStatus.prepend(dot);
}

function setRunState(text, state) {
  ui.runState.textContent = text;
  ui.runState.classList.toggle("is-error", state === "error");
  ui.runState.classList.toggle("is-ready", state === "ready");
  ui.runState.classList.toggle("is-loading", state === "loading");
}

function selectImage(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  selectedImage = null;
  ui.imageFile.value = "";
  if (file) {
    if (!file.type.startsWith("image/")) {
      setRunState("Select a supported local image file.", "error");
    } else if (file.size > MAX_IMAGE_BYTES) {
      setRunState("Image exceeds the 20 MiB limit.", "error");
    } else {
      selectedImage = file;
      previewUrl = URL.createObjectURL(file);
      ui.imagePreview.src = previewUrl;
      ui.imagePreviewWrap.hidden = false;
      ui.imageState.textContent = "Image selected locally";
      setRunState(
        !interpreterConfigured
          ? "Image selected; the local Python interpreter is unavailable."
          : modelMatchesSelection()
            ? "Image ready for local analysis."
            : "Image selected; load the chosen model/checkpoint before analysis.",
        interpreterConfigured ? "ready" : "error",
      );
    }
  }
  if (!selectedImage) {
    ui.imagePreview.removeAttribute("src");
    ui.imagePreviewWrap.hidden = true;
    ui.imageState.textContent = "No image selected";
  }
  updateAnalyzeButton();
}

function updateAnalyzeButton() {
  ui.loadModelButton.disabled = busy || !interpreterConfigured;
  ui.analyzeButton.disabled = busy || !interpreterConfigured
    || !modelMatchesSelection() || !selectedImage;
}

function checkpointSelectionChanged() {
  if (modelLoaded && loadedModelMetadata) {
    if (modelMatchesSelection()) {
      renderLoadedModel(loadedModelMetadata);
    } else {
      ui.modelStateLabel.textContent = loadedCheckpointKey === null ? "PATH NEEDED" : "RELOAD REQUIRED";
      if (loadedCheckpointKey === null) {
        ui.modelStateCopy.textContent = "The loaded model's checkpoint path is intentionally not returned. Re-enter it and click Load Model to confirm the selection.";
        setRunState("Re-enter the local checkpoint path and click Load Model before analysis.", "ready");
      } else {
        ui.modelStateCopy.textContent = "The selected checkpoint differs from the loaded model. Load the selected model before running another analysis.";
        setRunState("Checkpoint selection changed; click Load Model before analysis.", "ready");
      }
    }
  }
  updateAnalyzeButton();
}

function selectedCheckpointKey() {
  return ui.checkpointPath.value.trim();
}

function modelMatchesSelection() {
  return modelLoaded && loadedCheckpointKey !== null
    && loadedCheckpointKey === selectedCheckpointKey();
}

async function loadModel() {
  if (!interpreterConfigured || busy) return;
  busy = true;
  updateAnalyzeButton();
  setRunState("Loading and verifying the selected OpenMedical model locally. This may take a few minutes.", "loading");
  setStatus("The model is being initialized in a local Python worker.", "");

  try {
    const checkpointKey = selectedCheckpointKey();
    const response = await fetch("/api/load-model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: ui.modelSelect.value,
        checkpoint_path: checkpointKey || null,
      }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || `Local model load failed (${response.status}).`);
    if (payload.model_loaded !== true || !validModel(payload.model)) {
      throw new Error("The local service did not confirm a valid loaded model.");
    }

    modelLoaded = true;
    loadedCheckpointKey = checkpointKey;
    loadedModelMetadata = payload.model;
    renderLoadedModel(payload.model);
    setRunState("Model loaded and ready. Select a local image to run analysis.", "ready");
    setStatus("OpenMedical model loaded and retained by the local inference worker.", "success");
  } catch (error) {
    modelLoaded = false;
    loadedCheckpointKey = null;
    loadedModelMetadata = null;
    ui.modelStateLabel.textContent = "LOAD FAILED";
    ui.modelStateCopy.textContent = error instanceof Error ? error.message : "Could not load the OpenMedical model.";
    setRunState(ui.modelStateCopy.textContent, "error");
    setStatus(ui.modelStateCopy.textContent, "error");
  } finally {
    busy = false;
    updateAnalyzeButton();
  }
}

function renderLoadedModel(model) {
  ui.modelStateLabel.textContent = "LOADED";
  const auc = typeof model.best_auc === "number" ? formatNumber(model.best_auc, 3) : "not reported";
  const device = typeof model.device === "string" ? model.device : "not reported";
  const temperature = typeof model.temperature === "number" ? formatNumber(model.temperature, 2) : "not reported";
  ui.modelStateCopy.textContent = `${model.name} | AUC ${auc} | ${device} | T=${temperature} | ${model.image_size}px | ${model.num_classes} classes. Reused for subsequent analyses until another checkpoint is loaded.`;
}

async function runAnalysis() {
  if (!interpreterConfigured || !modelMatchesSelection() || !selectedImage || busy) return;
  clearResults();
  busy = true;
  updateAnalyzeButton();
  ui.copyHandoff.disabled = true;
  ui.downloadHandoff.disabled = true;
  setRunState("Analyzing locally with the loaded model. This may take a few minutes.", "loading");
  setStatus("Analysis in progress. Image bytes stay on this machine.", "");

  try {
    const imageBase64 = await fileToBase64(selectedImage);
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: ui.modelSelect.value,
        checkpoint_path: ui.checkpointPath.value.trim() || null,
        image_base64: imageBase64,
      }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || `Local inference failed (${response.status}).`);
    loadGraph(validateGraph(payload), "Analysis completed locally.");
    setRunState("Analysis complete. Review the model output before forwarding it.", "ready");
  } catch (error) {
    setRunState(error instanceof Error ? error.message : "Analysis failed.", "error");
    setStatus(error instanceof Error ? error.message : "Analysis failed.", "error");
  } finally {
    busy = false;
    updateAnalyzeButton();
    ui.copyHandoff.disabled = !activeGraph;
    ui.downloadHandoff.disabled = !activeGraph;
  }
}

async function fileToBase64(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

async function importGraphFile(file) {
  if (file.size > MAX_GRAPH_BYTES) {
    setStatus("Graph JSON exceeds the 512 KiB limit.", "error");
    return;
  }
  try {
    loadGraph(validateGraph(JSON.parse(await file.text())), "Graph result imported locally.");
  } catch (error) {
    setStatus(error instanceof Error ? error.message : "Could not read the graph JSON.", "error");
  }
}

function loadGraph(graph, message) {
  activeGraph = graph;
  selectedNodeId = "analysis-1";
  ui.results.hidden = false;
  ui.clearResults.disabled = false;
  ui.copyHandoff.disabled = false;
  ui.downloadHandoff.disabled = false;
  renderSummary();
  renderModel();
  renderRiskDetails();
  renderKeyFindings();
  renderFindingsTable();
  renderGraph();
  renderDetails();
  ui.handoffPreview.textContent = JSON.stringify(graph.agent_handoff, null, 2);
  setStatus(message, "success");
}

function renderSummary() {
  const { analysis } = activeGraph;
  const healthIndex = analysis.health_index;
  const formattedHealthIndex = formatNumber(healthIndex, 1);
  ui.healthIndex.textContent = `${formattedHealthIndex}/100`;
  ui.healthIndexMeter.value = healthIndex;
  ui.healthIndexMeter.setAttribute("aria-valuetext", `${formattedHealthIndex} out of 100; source model health index`);
  ui.healthIndexMeter.className = `health-index-meter ${healthIndex >= 80 ? "index-high" : healthIndex >= 50 ? "index-mid" : "index-low"}`;
  ui.riskLevel.textContent = analysis.risk_level;
  ui.riskLevel.className = `risk-value risk-${analysis.risk_level.toLowerCase()}`;
  ui.riskSummaryCard.className = `summary-card risk-summary-card risk-${analysis.risk_level.toLowerCase()}`;
  ui.positiveCount.textContent = String(analysis.positive_count);
  ui.borderlineCount.textContent = String(analysis.borderline_count);
  ui.classCount.textContent = `${analysis.class_count} classes`;
  ui.graphCount.textContent = `${activeGraph.nodes.length} nodes / ${activeGraph.edges.length} edges`;
}

function renderModel() {
  const model = activeGraph.model;
  ui.modelFacts.replaceChildren();
  appendFact(ui.modelFacts, "Model", model.name);
  appendFact(ui.modelFacts, "Checkpoint", model.checkpoint_name || "Default search");
  appendFact(ui.modelFacts, "Device", model.device || "Not reported");
  appendFact(ui.modelFacts, "Validation AUC", typeof model.best_auc === "number" ? formatNumber(model.best_auc, 3) : "Not reported");
  appendFact(ui.modelFacts, "Temperature", typeof model.temperature === "number" ? `T=${formatNumber(model.temperature, 2)}` : "Not reported");
  appendFact(ui.modelFacts, "Input", `${model.image_size || 512}px`);
  appendFact(ui.modelFacts, "Classes", String(model.num_classes || CLASS_COUNT));
}

function renderRiskDetails() {
  const details = activeGraph.agent_handoff.analysis.risk_details;
  ui.riskDetails.replaceChildren();
  ui.riskPanel.classList.toggle("is-high", activeGraph.analysis.risk_level === "HIGH");
  ui.riskPanel.hidden = details.length === 0;
  for (const detail of details) {
    const item = document.createElement("li");
    item.textContent = detail;
    ui.riskDetails.append(item);
  }
}

function renderKeyFindings() {
  const analysis = activeGraph.agent_handoff.analysis;
  const highlighted = [
    ...analysis.positive_findings.map((item) => ({ ...item, status: "positive" })),
    ...analysis.borderline_findings.map((item) => ({ ...item, status: "borderline" })),
  ];
  ui.keyFindings.replaceChildren();
  ui.keyFindingCount.textContent = `${highlighted.length} items`;
  for (const item of highlighted) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `finding-card status-${item.status}`;
    button.setAttribute("aria-label", `${item.label}, ${item.prediction}, probability ${formatNumber(item.probability, 4)}`);
    const name = document.createElement("strong");
    const summary = document.createElement("span");
    name.textContent = item.label.replaceAll("_", " ");
    summary.textContent = `${item.prediction} | ${item.confidence} | p=${formatNumber(item.probability, 4)}`;
    button.append(name, summary);
    button.addEventListener("click", () => {
      const target = activeGraph.nodes.find((node) => node.kind === "finding" && node.label === item.label);
      if (target) selectNode(target.id);
    });
    ui.keyFindings.append(button);
  }
}

function renderFindingsTable() {
  if (!activeGraph) return;
  const query = ui.classSearch.value.trim().toLocaleLowerCase();
  const filter = ui.statusFilter.value;
  const findings = activeGraph.nodes.filter((node) => node.kind === "finding");
  const visible = findings.filter((node) => {
    const matchesText = node.label.toLocaleLowerCase().includes(query);
    const matchesStatus = filter === "all" || node.properties.status === filter;
    return matchesText && matchesStatus;
  });
  ui.findingsBody.replaceChildren();
  for (const node of visible) {
    const row = document.createElement("tr");
    row.tabIndex = 0;
    row.setAttribute("aria-label", `View ${node.label} assessment`);
    row.classList.toggle("is-selected", node.id === selectedNodeId);
    row.addEventListener("click", () => selectNode(node.id));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectNode(node.id);
      }
    });
    const properties = node.properties;
    row.append(
      cell(node.label.replaceAll("_", " "), "finding-label"),
      probabilityCell(properties.probability),
      cell(formatNumber(properties.threshold, 3)),
      cell(properties.prediction),
      cell(properties.confidence),
      statusCell(properties.status)
    );
    ui.findingsBody.append(row);
  }
  ui.emptyFilter.hidden = visible.length !== 0;
}

function cell(text, className = "") {
  const element = document.createElement("td");
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

function probabilityCell(probability) {
  const cellElement = document.createElement("td");
  cellElement.className = "probability-cell";
  const number = document.createElement("span");
  number.textContent = formatNumber(probability, 4);
  const meter = document.createElement("progress");
  meter.className = "probability-meter";
  meter.max = 1;
  meter.value = Math.max(0, Math.min(1, probability));
  meter.setAttribute("aria-label", `Probability ${formatNumber(probability, 4)}`);
  cellElement.append(number, meter);
  return cellElement;
}

function statusCell(status) {
  const item = document.createElement("td");
  const badge = document.createElement("span");
  badge.className = `status-pill ${status}`;
  badge.textContent = status;
  item.append(badge);
  return item;
}

function renderGraph() {
  const svg = ui.graphSvg;
  svg.replaceChildren();
  const findings = activeGraph.nodes.filter((node) => node.kind === "finding");
  const width = 1000;
  const cardWidth = 456;
  const cardHeight = 70;
  const startY = 190;
  const rowStep = 92;
  const rows = CLASS_COUNT / 2;
  const height = startY + rows * rowStep + 25;
  const centerX = width / 2;
  const root = activeGraph.nodes.find((node) => node.kind === "analysis");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("aria-label", "One model assessment linked to 14 pathology class assessments.");
  svg.append(
    svgElement("title", {}, "OpenMedical model assessment graph"),
    svgElement("desc", {}, "Directed assesses relationships connect the analysis summary to each model class.")
  );

  for (let index = 0; index < findings.length; index += 1) {
    const finding = findings[index];
    const column = index < rows ? 0 : 1;
    const row = index % rows;
    const x = column === 0 ? 28 : width - cardWidth - 28;
    const y = startY + row * rowStep;
    const edge = activeGraph.edges.find((candidate) => candidate.to === finding.id);
    const style = STATUS_STYLES[finding.properties.status];
    const targetX = x + cardWidth / 2;
    svg.append(svgElement("path", {
      d: `M ${centerX} 126 C ${centerX} 158 ${targetX} 158 ${targetX} ${y}`,
      class: "graph-edge",
      stroke: STATUS_STYLES[edge.properties.status]?.stroke ?? style.stroke,
    }));
  }

  const rootGroup = svgElement("g", { "data-node-id": root.id, class: "graph-node" });
  rootGroup.append(
    svgElement("rect", { x: 360, y: 24, width: 280, height: 102, rx: 12, fill: "#e0f2e7", stroke: "#176657" }),
    svgText("Model assessment", 380, 49, "graph-root-title"),
    svgText(`${activeGraph.model.name}`, 380, 70, "graph-root-meta"),
    svgText(`Health index: ${formatNumber(activeGraph.analysis.health_index, 1)}/100`, 380, 91, "graph-root-meta"),
    svgText(`Risk level: ${activeGraph.analysis.risk_level}`, 380, 110, "graph-root-meta")
  );
  addNodeInteraction(rootGroup, root, true);
  svg.append(rootGroup);

  for (let index = 0; index < findings.length; index += 1) {
    const finding = findings[index];
    const column = index < rows ? 0 : 1;
    const row = index % rows;
    const x = column === 0 ? 28 : width - cardWidth - 28;
    const y = startY + row * rowStep;
    const properties = finding.properties;
    const style = STATUS_STYLES[properties.status];
    const group = svgElement("g", { "data-node-id": finding.id, class: `graph-node status-${properties.status}` });
    group.append(
      svgElement("rect", { x, y, width: cardWidth, height: cardHeight, rx: 10, fill: style.fill, stroke: style.stroke }),
      svgText(truncate(finding.label.replaceAll("_", " "), 42), x + 15, y + 26, "graph-finding-title"),
      svgText(
        `${properties.prediction} | ${properties.confidence} | p=${formatNumber(properties.probability, 4)}`,
        x + 15, y + 48, "graph-finding-meta"
      ),
      svgText(properties.status.toUpperCase(), x + cardWidth - 16, y + 26, "graph-finding-status", {
        fill: style.text,
        "text-anchor": "end",
      })
    );
    addNodeInteraction(group, finding, false);
    svg.append(group);
  }
  updateSelectedNode();
}

function addNodeInteraction(element, node, isAnalysis) {
  element.setAttribute("role", "button");
  element.setAttribute("tabindex", "0");
  element.setAttribute("aria-label", isAnalysis
    ? "Open analysis summary details"
    : `${node.label}, ${node.properties.prediction}, ${node.properties.confidence}`);
  element.setAttribute("aria-pressed", String(node.id === selectedNodeId));
  element.addEventListener("click", () => selectNode(node.id));
  element.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      selectNode(node.id);
    }
  });
}

function selectNode(id) {
  selectedNodeId = id;
  updateSelectedNode();
  renderFindingsTable();
}

function updateSelectedNode() {
  if (!activeGraph) return;
  for (const group of ui.graphSvg.querySelectorAll("[data-node-id]")) {
    const selected = group.getAttribute("data-node-id") === selectedNodeId;
    group.classList.toggle("is-selected", selected);
    group.setAttribute("aria-pressed", String(selected));
  }
  renderDetails();
}

function renderDetails() {
  if (!activeGraph) return;
  const node = activeGraph.nodes.find((candidate) => candidate.id === selectedNodeId);
  if (!node) return;
  ui.detailsFacts.replaceChildren();
  ui.selectionKind.textContent = node.kind.toUpperCase();
  ui.detailsTitle.textContent = node.label;
  if (node.kind === "analysis") {
    ui.detailsDescription.textContent = "Source model output prepared for the outer IWS Agent.";
    appendFact(ui.detailsFacts, "Model", activeGraph.model.name);
    appendFact(ui.detailsFacts, "Checkpoint", activeGraph.model.checkpoint_name || "Default search");
    appendFact(ui.detailsFacts, "Health index", `${formatNumber(activeGraph.analysis.health_index, 1)}/100`);
    appendFact(ui.detailsFacts, "Risk level", activeGraph.analysis.risk_level);
    appendFact(ui.detailsFacts, "Classes", String(activeGraph.analysis.class_count));
    appendFact(ui.detailsFacts, "Positive", String(activeGraph.analysis.positive_count));
    appendFact(ui.detailsFacts, "Borderline", String(activeGraph.analysis.borderline_count));
    if (typeof activeGraph.model.device === "string") appendFact(ui.detailsFacts, "Device", activeGraph.model.device);
    return;
  }
  const properties = node.properties;
  ui.detailsDescription.textContent = "Source model assessment; not a diagnosis.";
  appendFact(ui.detailsFacts, "Model status", properties.status);
  appendFact(ui.detailsFacts, "Prediction", properties.prediction);
  appendFact(ui.detailsFacts, "Probability", formatNumber(properties.probability, 4));
  appendFact(ui.detailsFacts, "Threshold", formatNumber(properties.threshold, 3));
  appendFact(ui.detailsFacts, "Confidence", properties.confidence);
  appendFact(ui.detailsFacts, "Severity weight", formatNumber(properties.severity_weight, 2));
}

function appendFact(list, label, value) {
  const row = document.createElement("div");
  const term = document.createElement("dt");
  const detail = document.createElement("dd");
  term.textContent = label;
  detail.textContent = value;
  row.append(term, detail);
  list.append(row);
}

async function copyAgentHandoff() {
  if (!activeGraph) return;
  const text = JSON.stringify(agentHandoffProjection(activeGraph.agent_handoff), null, 2);
  try {
    await navigator.clipboard.writeText(text);
    setHandoffStatus("Structured handoff copied for the external IWS Agent.");
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.className = "visually-hidden";
    document.body.append(textarea);
    textarea.select();
    const copied = document.execCommand("copy");
    textarea.remove();
    setHandoffStatus(copied
      ? "Structured handoff copied for the external IWS Agent."
      : "Copy was blocked; expand the handoff contract and copy its JSON.");
  }
}

function downloadAgentHandoff() {
  if (!activeGraph) return;
  const blob = new Blob([
    JSON.stringify(agentHandoffProjection(activeGraph.agent_handoff), null, 2),
  ], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "iws-medical-image-agent-handoff.json";
  link.click();
  URL.revokeObjectURL(url);
  setHandoffStatus("Structured handoff JSON downloaded.");
}

function agentHandoffProjection(handoff) {
  const analysis = handoff.analysis;
  return {
    schema_version: handoff.schema_version,
    model: Object.fromEntries(MODEL_KEYS.map((key) => [key, handoff.model[key]])),
    analysis: {
      health_index: analysis.health_index,
      temperature: analysis.temperature,
      risk_level: analysis.risk_level,
      classes: analysis.classes.map(projectClass),
      positive_findings: analysis.positive_findings.map(projectClass),
      borderline_findings: analysis.borderline_findings.map(projectClass),
      num_positive: analysis.num_positive,
      num_borderline: analysis.num_borderline,
      risk_details: [...analysis.risk_details],
      critical_missed: analysis.critical_missed.map(projectClass),
      high_conf_positives: analysis.high_conf_positives.map(projectClass),
    },
    disclaimer: handoff.disclaimer,
  };
}

function projectClass(item) {
  return Object.fromEntries(CLASS_KEYS.map((key) => [key, item[key]]));
}

function clearResults() {
  activeGraph = null;
  selectedNodeId = null;
  ui.results.hidden = true;
  ui.clearResults.disabled = true;
  ui.copyHandoff.disabled = true;
  ui.downloadHandoff.disabled = true;
  ui.graphFile.value = "";
  ui.findingsBody.replaceChildren();
  ui.graphSvg.replaceChildren();
  ui.riskDetails.replaceChildren();
  ui.keyFindings.replaceChildren();
  ui.modelFacts.replaceChildren();
  ui.detailsFacts.replaceChildren();
  ui.handoffPreview.textContent = "";
  ui.selectionKind.textContent = "NONE";
  ui.detailsTitle.textContent = "No analysis loaded";
  ui.detailsDescription.textContent = "Select a local image to run analysis or import an existing graph.";
  setHandoffStatus("");
  setStatus("Waiting for a local model result.", "");
}

function setStatus(message, state) {
  ui.liveStatus.textContent = message;
  ui.liveStatus.classList.toggle("is-error", state === "error");
  ui.liveStatus.classList.toggle("is-success", state === "success");
}

function setHandoffStatus(message) {
  ui.handoffStatus.textContent = message;
}

function svgElement(name, attributes, text) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function svgText(text, x, y, className, extraAttributes = {}) {
  return svgElement("text", { x, y, class: className, ...extraAttributes }, text);
}

function isRecord(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function formatNumber(value, digits) {
  return Number(value).toFixed(digits);
}

function truncate(value, limit) {
  return value.length > limit ? `${value.slice(0, limit - 1)}...` : value;
}

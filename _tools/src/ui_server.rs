#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use medical_image_graph::{MODEL_ID, MODEL_NAME, build_graph_from_json};
use serde::Deserialize;
use serde_json::{Value, json};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_REQUEST_BYTES: usize = 30 * 1024 * 1024;
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_CHECKPOINT_PATH_BYTES: usize = 4096;
const MAX_WORKER_RESPONSE_BYTES: usize = 1024 * 1024;

struct AppConfig {
    openmedical_root: PathBuf,
    python: Option<PathBuf>,
    python_status: String,
    port: u16,
    model_runtime: Mutex<ModelRuntime>,
}

#[derive(Default)]
struct ModelRuntime {
    worker: Option<InferenceWorker>,
}

struct InferenceWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    checkpoint_path: Option<String>,
    model: Value,
}

struct HttpRequest {
    method: String,
    target: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

#[derive(Debug)]
struct HttpError {
    status: u16,
    message: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AnalyzeRequest {
    model_id: String,
    #[serde(default)]
    checkpoint_path: Option<String>,
    image_base64: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadModelRequest {
    model_id: String,
    #[serde(default)]
    checkpoint_path: Option<String>,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }
}

pub(super) fn serve(
    openmedical_root: &OsStr,
    python_override: Option<&OsStr>,
    port: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    let openmedical_root = PathBuf::from(openmedical_root);
    if !openmedical_root.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "OpenMedical project root is not an accessible directory",
        )
        .into());
    }

    let (python, python_status) = match super::resolve_python(python_override) {
        Ok(path) if path.is_file() => (Some(path), "Inference interpreter configured".to_owned()),
        Ok(_) => (
            None,
            "Configured Python interpreter is not an accessible file".to_owned(),
        ),
        Err(error) => (None, error.to_string()),
    };
    let config = AppConfig {
        openmedical_root,
        python,
        python_status,
        port,
        model_runtime: Mutex::new(ModelRuntime::default()),
    };
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!("IWS Medical Image workspace listening on http://127.0.0.1:{port}/ (loopback only)");

    for stream in listener.incoming().flatten() {
        handle_connection(stream, &config);
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, config: &AppConfig) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let request = {
        let mut reader = BufReader::new(&mut stream);
        read_request(&mut reader)
    };
    let response = match request {
        Err(error) => error_response(error),
        Ok(request) => dispatch(request, config),
    };
    let _ = write_response(
        &mut stream,
        response.status,
        response.content_type,
        &response.body,
    );
}

struct HttpResponse {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
}

fn dispatch(request: HttpRequest, config: &AppConfig) -> HttpResponse {
    if !host_is_local(&request, config.port) {
        return json_error(403, "Request host is not allowed.");
    }
    let path = request.target.split('?').next().unwrap_or_default();
    match (request.method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") => {
            static_response("index.html", "text/html; charset=utf-8")
        }
        ("GET", "/styles.css") => static_response("styles.css", "text/css; charset=utf-8"),
        ("GET", "/app.js") => static_response("app.js", "text/javascript; charset=utf-8"),
        ("GET", "/graph_validation.js") => {
            static_response("graph_validation.js", "text/javascript; charset=utf-8")
        }
        ("GET", "/api/models") => model_catalog_response(config),
        ("POST", "/api/load-model") => {
            if !origin_is_local(&request, config.port) {
                return json_error(403, "Request origin is not allowed.");
            }
            load_model_request(request, config)
        }
        ("POST", "/api/analyze") => {
            if !origin_is_local(&request, config.port) {
                return json_error(403, "Request origin is not allowed.");
            }
            analyze_request(request, config)
        }
        _ => json_error(404, "Route not found."),
    }
}

fn host_is_local(request: &HttpRequest, port: u16) -> bool {
    let expected_ip = format!("127.0.0.1:{port}");
    let expected_localhost = format!("localhost:{port}");
    request
        .headers
        .get("host")
        .is_some_and(|host| host == &expected_ip || host == &expected_localhost)
}

fn origin_is_local(request: &HttpRequest, port: u16) -> bool {
    let expected_ip = format!("http://127.0.0.1:{port}");
    let expected_localhost = format!("http://localhost:{port}");
    request
        .headers
        .get("origin")
        .is_some_and(|origin| origin == &expected_ip || origin == &expected_localhost)
}

fn model_catalog_response(config: &AppConfig) -> HttpResponse {
    let mut runtime = match config.model_runtime.lock() {
        Ok(runtime) => runtime,
        Err(_) => return json_error(500, "Could not access local model state."),
    };
    let worker_stopped = match runtime.worker.as_mut() {
        Some(worker) => match worker.is_running() {
            Ok(is_running) => !is_running,
            Err(_) => return json_error(500, "Could not verify the local model worker."),
        },
        None => false,
    };
    if worker_stopped {
        runtime.worker.take();
    }
    let worker = runtime.worker.as_ref();
    json_response(
        200,
        &json!({
            "models": [{
                "model_id": MODEL_ID,
                "name": MODEL_NAME,
                "class_count": 14,
                "image_size": 512,
                "supports_checkpoint_override": true
            }],
            "interpreter_configured": config.python.is_some(),
            "model_loaded": worker.is_some(),
            "loaded_checkpoint_is_default": worker.map(|worker| worker.checkpoint_path.is_none()),
            "model": worker.map(|worker| worker.model.clone()),
            "message": if worker.is_some() {
                "OpenMedical model is loaded in the local inference worker."
            } else if config.python.is_some() {
                "Interpreter path exists; load the model to verify PyTorch, source imports, and checkpoint."
            } else {
                config.python_status.as_str()
            },
            "handoff_schema": "iws.medical_image.agent_handoff.v1"
        }),
    )
}

fn load_model_request(request: HttpRequest, config: &AppConfig) -> HttpResponse {
    if !request
        .headers
        .get("content-type")
        .is_some_and(|content_type| content_type.starts_with("application/json"))
    {
        return json_error(415, "Expected an application/json model request.");
    }
    let Some(python) = config.python.as_ref() else {
        return json_error(503, &config.python_status);
    };
    let request: LoadModelRequest = match serde_json::from_slice(&request.body) {
        Ok(request) => request,
        Err(_) => return json_error(400, "Invalid model request JSON."),
    };
    if request.model_id != MODEL_ID {
        return json_error(400, "Unsupported model profile.");
    }
    let checkpoint_path = match validate_checkpoint_path(request.checkpoint_path) {
        Ok(checkpoint_path) => checkpoint_path,
        Err(response) => return response,
    };
    let mut runtime = match config.model_runtime.lock() {
        Ok(runtime) => runtime,
        Err(_) => return json_error(500, "Could not access local model state."),
    };

    let reusable_model = match runtime.worker.as_mut() {
        Some(worker) => match worker.is_running() {
            Ok(true) if worker.checkpoint_path == checkpoint_path => Some(worker.model.clone()),
            Ok(_) => None,
            Err(_) => return json_error(500, "Could not verify the local model worker."),
        },
        None => None,
    };
    if let Some(model) = reusable_model {
        return json_response(
            200,
            &json!({
                "model_loaded": true,
                "already_loaded": true,
                "model": model,
                "message": "The selected OpenMedical model is already loaded."
            }),
        );
    }

    runtime.worker.take();
    let worker = match InferenceWorker::load(python, &config.openmedical_root, checkpoint_path) {
        Ok(worker) => worker,
        Err(error) => return json_error(502, &error),
    };
    let model = worker.model.clone();
    runtime.worker = Some(worker);
    json_response(
        200,
        &json!({
            "model_loaded": true,
            "already_loaded": false,
            "model": model,
            "message": "OpenMedical model loaded in the persistent local inference worker."
        }),
    )
}

fn analyze_request(request: HttpRequest, config: &AppConfig) -> HttpResponse {
    if !request
        .headers
        .get("content-type")
        .is_some_and(|content_type| content_type.starts_with("application/json"))
    {
        return json_error(415, "Expected an application/json analysis request.");
    }
    if config.python.is_none() {
        return json_error(503, &config.python_status);
    }
    let request: AnalyzeRequest = match serde_json::from_slice(&request.body) {
        Ok(request) => request,
        Err(_) => return json_error(400, "Invalid analysis request JSON."),
    };
    if request.model_id != MODEL_ID {
        return json_error(400, "Unsupported model profile.");
    }
    let checkpoint_path = match validate_checkpoint_path(request.checkpoint_path) {
        Ok(checkpoint_path) => checkpoint_path,
        Err(response) => return response,
    };
    match decode_base64(&request.image_base64) {
        Ok(_) => {}
        Err(error) => return error_response(error),
    }
    let mut runtime = match config.model_runtime.lock() {
        Ok(runtime) => runtime,
        Err(_) => return json_error(500, "Could not access local model state."),
    };
    let Some(worker) = runtime.worker.as_mut() else {
        return json_error(409, "Load the OpenMedical model before analysis.");
    };
    if worker.checkpoint_path != checkpoint_path {
        return json_error(
            409,
            "Selected checkpoint differs from the loaded model. Load the selected model first.",
        );
    }
    match worker.is_running() {
        Ok(true) => {}
        Ok(false) => {
            runtime.worker.take();
            return json_error(503, "The local model worker stopped; load the model again.");
        }
        Err(_) => return json_error(500, "Could not verify the local model worker."),
    }
    let response = match worker.request(&json!({
        "operation": "analyze",
        "image_base64": request.image_base64,
    })) {
        Ok(response) => response,
        Err(error) => {
            runtime.worker.take();
            return json_error(502, &error);
        }
    };
    if response.get("ok").and_then(Value::as_bool) != Some(true) {
        let error = response
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("Local image analysis failed.");
        return json_error(502, error);
    }
    let Some(mut analysis) = response.get("analysis").cloned() else {
        return json_error(502, "Local inference returned no analysis result.");
    };
    if !analysis.is_object() {
        return json_error(502, "Local inference returned an invalid analysis result.");
    }
    analysis["model"] = worker.model.clone();
    let graph = match serde_json::to_vec(&analysis)
        .map_err(|_| "Could not serialize the local analysis result.".to_owned())
        .and_then(|analysis| build_graph_from_json(&analysis).map_err(|error| error.to_string()))
    {
        Ok(graph) => graph,
        Err(error) => return json_error(422, &error),
    };
    match serde_json::to_value(graph) {
        Ok(result) => json_response(200, &result),
        Err(_) => json_error(500, "Could not serialize the graph result."),
    }
}

fn validate_checkpoint_path(
    checkpoint_path: Option<String>,
) -> Result<Option<String>, HttpResponse> {
    match checkpoint_path {
        Some(path) if path.is_empty() => Ok(None),
        Some(path)
            if path.len() > MAX_CHECKPOINT_PATH_BYTES
                || path.chars().any(char::is_control)
                || !Path::new(&path).is_file() =>
        {
            Err(json_error(
                400,
                "Selected checkpoint is not a readable local file.",
            ))
        }
        path => Ok(path),
    }
}

impl InferenceWorker {
    fn load(
        python: &Path,
        openmedical_root: &Path,
        checkpoint_path: Option<String>,
    ) -> Result<Self, String> {
        let bridge = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("python")
            .join("openmedical_infer.py");
        let mut child = Command::new(python)
            .arg("-u")
            .arg(bridge)
            .arg("--worker")
            .arg(openmedical_root)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "Could not start the configured local Python worker.".to_owned())?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Local Python worker input was unavailable.".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Local Python worker output was unavailable.".to_owned())?;
        let mut worker = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            checkpoint_path: checkpoint_path.clone(),
            model: Value::Null,
        };
        let response = worker.request(&json!({
            "operation": "load_model",
            "model_id": MODEL_ID,
            "checkpoint_path": checkpoint_path,
        }))?;
        if response.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(response
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("OpenMedical model loading failed.")
                .to_owned());
        }
        let Some(model) = response.get("model").cloned() else {
            return Err("OpenMedical model loading returned no metadata.".to_owned());
        };
        if !valid_model_metadata(&model) {
            return Err("OpenMedical model metadata is invalid.".to_owned());
        }
        worker.model = model;
        Ok(worker)
    }

    fn request(&mut self, request: &Value) -> Result<Value, String> {
        if !self.is_running()? {
            return Err("The local Python inference worker is not running.".to_owned());
        }
        serde_json::to_writer(&mut self.stdin, request)
            .map_err(|_| "Could not send a request to the local Python worker.".to_owned())?;
        self.stdin
            .write_all(b"\n")
            .and_then(|()| self.stdin.flush())
            .map_err(|_| "Could not send a request to the local Python worker.".to_owned())?;

        let mut response = Vec::new();
        let bytes_read = (&mut self.stdout)
            .take((MAX_WORKER_RESPONSE_BYTES + 1) as u64)
            .read_until(b'\n', &mut response)
            .map_err(|_| "Could not read the local Python worker response.".to_owned())?;
        if bytes_read == 0
            || response.len() > MAX_WORKER_RESPONSE_BYTES
            || response.last() != Some(&b'\n')
        {
            return Err("The local Python worker returned an invalid response.".to_owned());
        }
        serde_json::from_slice(&response)
            .map_err(|_| "The local Python worker returned invalid JSON.".to_owned())
    }

    fn is_running(&mut self) -> Result<bool, String> {
        self.child
            .try_wait()
            .map(|status| status.is_none())
            .map_err(|_| "Could not verify the local Python worker.".to_owned())
    }
}

impl Drop for InferenceWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn valid_model_metadata(model: &Value) -> bool {
    let required = [
        "model_id",
        "name",
        "checkpoint_name",
        "best_auc",
        "epoch",
        "stage",
        "device",
        "temperature",
        "image_size",
        "num_classes",
    ];
    let Some(object) = model.as_object() else {
        return false;
    };
    if object.len() != required.len()
        || required.iter().any(|key| !object.contains_key(*key))
        || model.get("model_id").and_then(Value::as_str) != Some(MODEL_ID)
        || model.get("name").and_then(Value::as_str) != Some(MODEL_NAME)
        || model.get("image_size").and_then(Value::as_u64) != Some(512)
        || model.get("num_classes").and_then(Value::as_u64) != Some(14)
    {
        return false;
    }
    let checkpoint_name_is_safe = match model.get("checkpoint_name") {
        Some(Value::Null) => true,
        Some(Value::String(name)) => {
            !name.is_empty() && !name.contains(['\\', '/']) && !name.chars().any(char::is_control)
        }
        _ => false,
    };
    let valid_auc = optional_number_in_range(model.get("best_auc"), 0.0, 1.0);
    let valid_epoch = optional_integer(model.get("epoch"));
    let valid_stage = optional_integer(model.get("stage"));
    let valid_device = match model.get("device") {
        Some(Value::Null) => true,
        Some(Value::String(device)) => {
            !device.is_empty() && device.len() <= 32 && !device.chars().any(char::is_control)
        }
        _ => false,
    };
    let valid_temperature = match model.get("temperature") {
        Some(Value::Null) => true,
        Some(Value::Number(value)) => value
            .as_f64()
            .is_some_and(|value| value.is_finite() && value > 0.0),
        _ => false,
    };
    checkpoint_name_is_safe
        && valid_auc
        && valid_epoch
        && valid_stage
        && valid_device
        && valid_temperature
}

fn optional_number_in_range(value: Option<&Value>, minimum: f64, maximum: f64) -> bool {
    match value {
        Some(Value::Null) => true,
        Some(Value::Number(value)) => value
            .as_f64()
            .is_some_and(|value| value.is_finite() && (minimum..=maximum).contains(&value)),
        _ => false,
    }
}

fn optional_integer(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Null) => true,
        Some(Value::Number(value)) => value.as_i64().is_some(),
        _ => false,
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>, HttpError> {
    if input.is_empty() || !input.len().is_multiple_of(4) || input.len() > MAX_REQUEST_BYTES {
        return Err(HttpError::bad_request("Image data is empty or malformed."));
    }
    let (blocks, remainder) = input.as_bytes().as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(HttpError::bad_request("Image data is malformed."));
    }
    let mut output = Vec::with_capacity((input.len() / 4) * 3);
    let block_count = input.len() / 4;
    for (index, block) in blocks.iter().enumerate() {
        let last = index + 1 == block_count;
        if block[0] == b'=' || block[1] == b'=' {
            return Err(HttpError::bad_request("Image data is malformed."));
        }
        let pad_c = block[2] == b'=';
        let pad_d = block[3] == b'=';
        if (pad_c || pad_d) && !last || (pad_c && !pad_d) {
            return Err(HttpError::bad_request("Image data is malformed."));
        }
        let a = base64_value(block[0])
            .ok_or_else(|| HttpError::bad_request("Image data is malformed."))?;
        let b = base64_value(block[1])
            .ok_or_else(|| HttpError::bad_request("Image data is malformed."))?;
        let c = if pad_c {
            0
        } else {
            base64_value(block[2])
                .ok_or_else(|| HttpError::bad_request("Image data is malformed."))?
        };
        let d = if pad_d {
            0
        } else {
            base64_value(block[3])
                .ok_or_else(|| HttpError::bad_request("Image data is malformed."))?
        };
        output.push((a << 2) | (b >> 4));
        if !pad_c {
            output.push((b << 4) | (c >> 2));
        }
        if !pad_d {
            output.push((c << 6) | d);
        }
        if output.len() > MAX_IMAGE_BYTES {
            return Err(HttpError::new(413, "Image exceeds the 20 MiB limit."));
        }
    }
    if output.is_empty() {
        return Err(HttpError::bad_request("Image data is empty."));
    }
    Ok(output)
}

fn base64_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn read_request(reader: &mut impl BufRead) -> Result<HttpRequest, HttpError> {
    let mut request_line = String::new();
    reader
        .read_line(&mut request_line)
        .map_err(|_| HttpError::bad_request("Could not read request line."))?;
    if request_line.is_empty() || request_line.len() > 8 * 1024 {
        return Err(HttpError::bad_request("Request line is invalid."));
    }
    let mut fields = request_line.split_whitespace();
    let method = fields
        .next()
        .ok_or_else(|| HttpError::bad_request("Request method is missing."))?;
    let target = fields
        .next()
        .ok_or_else(|| HttpError::bad_request("Request target is missing."))?;
    let version = fields
        .next()
        .ok_or_else(|| HttpError::bad_request("HTTP version is missing."))?;
    if fields.next().is_some() || !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
        return Err(HttpError::bad_request("Request line is invalid."));
    }

    let mut headers = HashMap::new();
    let mut header_bytes = request_line.len();
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|_| HttpError::bad_request("Could not read request headers."))?;
        if read == 0 {
            return Err(HttpError::bad_request("Request headers are incomplete."));
        }
        header_bytes += read;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(HttpError::new(
                431,
                "Request headers exceed the size limit.",
            ));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| HttpError::bad_request("Request header is malformed."))?;
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim().to_owned();
        if headers.insert(name, value).is_some() {
            return Err(HttpError::bad_request(
                "Duplicate request headers are not supported.",
            ));
        }
    }
    if headers.contains_key("transfer-encoding") {
        return Err(HttpError::bad_request(
            "Transfer-encoded requests are not supported.",
        ));
    }
    let content_length = headers
        .get("content-length")
        .map(|value| {
            value
                .parse::<usize>()
                .map_err(|_| HttpError::bad_request("Content-Length is invalid."))
        })
        .transpose()?
        .unwrap_or(0);
    if content_length > MAX_REQUEST_BYTES {
        return Err(HttpError::new(413, "Request body exceeds the size limit."));
    }
    let mut body = vec![0; content_length];
    reader
        .read_exact(&mut body)
        .map_err(|_| HttpError::bad_request("Request body is incomplete."))?;
    Ok(HttpRequest {
        method: method.to_owned(),
        target: target.to_owned(),
        headers,
        body,
    })
}

fn static_response(name: &str, content_type: &'static str) -> HttpResponse {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("_representations")
        .join(name);
    match fs::read(path) {
        Ok(body) => HttpResponse {
            status: 200,
            content_type,
            body,
        },
        Err(_) => json_error(404, "Representation asset is unavailable."),
    }
}

fn json_response(status: u16, value: &Value) -> HttpResponse {
    match serde_json::to_vec(value) {
        Ok(body) => HttpResponse {
            status,
            content_type: "application/json; charset=utf-8",
            body,
        },
        Err(_) => json_error(500, "Could not serialize response."),
    }
}

fn json_error(status: u16, message: &str) -> HttpResponse {
    json_response(status, &json!({"error": message}))
}

fn error_response(error: HttpError) -> HttpResponse {
    json_error(error.status, &error.message)
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Content",
        431 => "Request Header Fields Too Large",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\n\
         X-Frame-Options: DENY\r\n\
         Content-Security-Policy: default-src 'self'; connect-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'\r\n\
         Cache-Control: no-store\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(python: Option<PathBuf>) -> AppConfig {
        AppConfig {
            openmedical_root: PathBuf::from("."),
            python,
            python_status: "Python interpreter is unavailable.".to_owned(),
            port: 8765,
            model_runtime: Mutex::new(ModelRuntime::default()),
        }
    }

    #[test]
    fn decodes_browser_image_payload() {
        assert_eq!(
            decode_base64("AQIDBA==").expect("valid base64"),
            [1, 2, 3, 4]
        );
    }

    #[test]
    fn rejects_malformed_browser_image_payload() {
        assert!(decode_base64("A===").is_err());
        assert!(decode_base64("AQID").is_ok());
        assert!(decode_base64("AQ=Z").is_err());
    }

    #[test]
    fn accepts_only_loopback_host_and_origin() {
        let mut headers = HashMap::new();
        headers.insert("host".to_owned(), "127.0.0.1:8765".to_owned());
        headers.insert("origin".to_owned(), "http://127.0.0.1:8765".to_owned());
        let request = HttpRequest {
            method: "POST".to_owned(),
            target: "/api/analyze".to_owned(),
            headers,
            body: Vec::new(),
        };
        assert!(host_is_local(&request, 8765));
        assert!(origin_is_local(&request, 8765));
    }

    #[test]
    fn reports_interpreter_configuration_separately_from_model_loaded_state() {
        let config = test_config(Some(PathBuf::from(r"D:\conda\envs\pytorch_env\python.exe")));
        let response = model_catalog_response(&config);
        let payload: Value = serde_json::from_slice(&response.body).expect("valid response JSON");

        assert_eq!(response.status, 200);
        assert_eq!(payload["interpreter_configured"], true);
        assert_eq!(payload["model_loaded"], false);
        assert!(payload.get("inference_ready").is_none());
        assert!(
            payload["message"]
                .as_str()
                .expect("message")
                .contains("load the model")
        );
    }

    #[test]
    fn only_accepts_safe_loaded_model_metadata() {
        let model = json!({
            "model_id": MODEL_ID,
            "name": MODEL_NAME,
            "checkpoint_name": "v5_stage2_latest.pth",
            "best_auc": 0.806,
            "epoch": 12,
            "stage": 2,
            "device": "cpu",
            "temperature": 0.7,
            "image_size": 512,
            "num_classes": 14
        });
        assert!(valid_model_metadata(&model));

        let unsafe_model = json!({
            "model_id": MODEL_ID,
            "name": MODEL_NAME,
            "checkpoint_name": r"D:\patient-data\v5_stage2_latest.pth",
            "best_auc": 0.806,
            "epoch": 12,
            "stage": 2,
            "device": "cpu",
            "temperature": 0.7,
            "image_size": 512,
            "num_classes": 14
        });
        assert!(!valid_model_metadata(&unsafe_model));
    }
}

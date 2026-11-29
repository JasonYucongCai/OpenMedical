#![forbid(unsafe_code)]

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};

use medical_image_graph::{MAX_INPUT_BYTES, MODEL_ID, build_graph_from_json, to_graphviz_dot};

mod ui_server;

const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const DEFAULT_UI_PORT: u16 = 8765;

#[derive(Clone, Copy)]
enum OutputFormat {
    Json,
    Dot,
}

struct Options {
    input: Option<OsString>,
    image: Option<OsString>,
    openmedical_root: Option<OsString>,
    python: Option<OsString>,
    model: Option<OsString>,
    checkpoint: Option<OsString>,
    output: Option<OsString>,
    format: OutputFormat,
    force: bool,
    serve: bool,
    port: u16,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("medical-image-graph: {error}");
        process::exit(2);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Some(options) = parse_options()? else {
        return Ok(());
    };
    if options.serve {
        let openmedical_root = options
            .openmedical_root
            .as_deref()
            .ok_or_else(|| invalid_input("--openmedical-root is required with --serve"))?;
        return ui_server::serve(openmedical_root, options.python.as_deref(), options.port);
    }
    let source_path = options
        .input
        .as_deref()
        .or(options.image.as_deref())
        .ok_or_else(|| invalid_input("provide exactly one of --input or --image"))?;
    let analysis = if let Some(input) = options.input.as_deref() {
        read_input(input)?
    } else {
        let image = options
            .image
            .as_deref()
            .ok_or_else(|| invalid_input("--image is required"))?;
        let openmedical_root = options
            .openmedical_root
            .as_deref()
            .ok_or_else(|| invalid_input("--openmedical-root is required with --image"))?;
        let model = match options.model.as_deref() {
            Some(model) => model
                .to_str()
                .ok_or_else(|| invalid_input("model identifier must be UTF-8"))?,
            None => MODEL_ID,
        };
        if model != MODEL_ID {
            return Err(invalid_input("unsupported model profile").into());
        }
        if let Some(checkpoint) = options.checkpoint.as_deref()
            && !Path::new(checkpoint).is_file()
        {
            return Err(invalid_input("selected checkpoint is not a readable file").into());
        }
        let python = resolve_python(options.python.as_deref())?;
        run_openmedical_inference(
            &python,
            openmedical_root,
            image,
            model,
            options.checkpoint.as_deref(),
        )?
    };
    let graph = build_graph_from_json(&analysis)?;
    let output = match options.format {
        OutputFormat::Json => {
            let mut json = serde_json::to_string_pretty(&graph)?;
            json.push('\n');
            json
        }
        OutputFormat::Dot => to_graphviz_dot(&graph),
    };

    if let Some(output_path) = options.output.as_deref()
        && source_path != OsStr::new("-")
        && aliases(source_path, output_path)?
    {
        return Err(invalid_input("source and output resolve to the same file").into());
    }
    if let Some(checkpoint) = options.checkpoint.as_deref()
        && let Some(output_path) = options.output.as_deref()
        && aliases(checkpoint, output_path)?
    {
        return Err(invalid_input("checkpoint and output resolve to the same file").into());
    }
    write_output(options.output.as_deref(), options.force, output.as_bytes())?;
    Ok(())
}

fn parse_options() -> Result<Option<Options>, io::Error> {
    let mut args = env::args_os().skip(1);
    let mut input = None;
    let mut image = None;
    let mut openmedical_root = None;
    let mut python = None;
    let mut model = None;
    let mut checkpoint = None;
    let mut output = None;
    let mut format = OutputFormat::Json;
    let mut force = false;
    let mut serve = false;
    let mut port = DEFAULT_UI_PORT;
    let mut port_was_set = false;

    while let Some(argument) = args.next() {
        if argument == OsStr::new("--help") || argument == OsStr::new("-h") {
            print_help();
            return Ok(None);
        } else if argument == OsStr::new("--serve") {
            if serve {
                return Err(invalid_input("--serve may only be supplied once"));
            }
            serve = true;
        } else if argument == OsStr::new("--input") || argument == OsStr::new("-i") {
            if input.is_some() {
                return Err(invalid_input("--input may only be supplied once"));
            }
            input = Some(
                args.next()
                    .ok_or_else(|| invalid_input("--input requires a path or '-'"))?,
            );
        } else if argument == OsStr::new("--image") {
            if image.is_some() {
                return Err(invalid_input("--image may only be supplied once"));
            }
            image = Some(
                args.next()
                    .ok_or_else(|| invalid_input("--image requires a path"))?,
            );
        } else if argument == OsStr::new("--openmedical-root") {
            if openmedical_root.is_some() {
                return Err(invalid_input(
                    "--openmedical-root may only be supplied once",
                ));
            }
            openmedical_root = Some(
                args.next()
                    .ok_or_else(|| invalid_input("--openmedical-root requires a path"))?,
            );
        } else if argument == OsStr::new("--python") {
            if python.is_some() {
                return Err(invalid_input("--python may only be supplied once"));
            }
            python = Some(
                args.next()
                    .ok_or_else(|| invalid_input("--python requires an interpreter path"))?,
            );
        } else if argument == OsStr::new("--model") {
            if model.is_some() {
                return Err(invalid_input("--model may only be supplied once"));
            }
            model = Some(
                args.next()
                    .ok_or_else(|| invalid_input("--model requires a model identifier"))?,
            );
        } else if argument == OsStr::new("--checkpoint") {
            if checkpoint.is_some() {
                return Err(invalid_input("--checkpoint may only be supplied once"));
            }
            checkpoint = Some(
                args.next()
                    .ok_or_else(|| invalid_input("--checkpoint requires a file path"))?,
            );
        } else if argument == OsStr::new("--port") {
            if port_was_set {
                return Err(invalid_input("--port may only be supplied once"));
            }
            let value = args
                .next()
                .ok_or_else(|| invalid_input("--port requires a number"))?;
            port = value
                .to_str()
                .and_then(|value| value.parse::<u16>().ok())
                .filter(|port| *port != 0)
                .ok_or_else(|| invalid_input("--port must be a non-zero TCP port"))?;
            port_was_set = true;
        } else if argument == OsStr::new("--output") || argument == OsStr::new("-o") {
            if output.is_some() {
                return Err(invalid_input("--output may only be supplied once"));
            }
            output = Some(
                args.next()
                    .ok_or_else(|| invalid_input("--output requires a path"))?,
            );
        } else if argument == OsStr::new("--format") || argument == OsStr::new("-f") {
            let value = args
                .next()
                .ok_or_else(|| invalid_input("--format requires 'json' or 'dot'"))?;
            format = match value.to_str() {
                Some("json") => OutputFormat::Json,
                Some("dot") => OutputFormat::Dot,
                _ => return Err(invalid_input("--format must be 'json' or 'dot'")),
            };
        } else if argument == OsStr::new("--force") {
            force = true;
        } else {
            return Err(invalid_input(
                "unknown argument; use --help to see available options",
            ));
        }
    }

    if serve {
        if input.is_some()
            || image.is_some()
            || output.is_some()
            || force
            || model.is_some()
            || checkpoint.is_some()
        {
            return Err(invalid_input(
                "--serve cannot be combined with file, image, model, or output options",
            ));
        }
        if openmedical_root.is_none() {
            return Err(invalid_input("--openmedical-root is required with --serve"));
        }
    } else {
        if port_was_set {
            return Err(invalid_input("--port is only valid with --serve"));
        }
        if input.is_some() == image.is_some() {
            return Err(invalid_input("provide exactly one of --input or --image"));
        }
        if image.is_some() && openmedical_root.is_none() {
            return Err(invalid_input(
                "--openmedical-root is required when using --image",
            ));
        }
        if input.is_some()
            && (openmedical_root.is_some()
                || python.is_some()
                || model.is_some()
                || checkpoint.is_some())
        {
            return Err(invalid_input(
                "--openmedical-root, --python, --model, and --checkpoint are only valid with --image",
            ));
        }
    }
    if force && output.is_none() {
        return Err(invalid_input("--force requires --output"));
    }
    Ok(Some(Options {
        input,
        image,
        openmedical_root,
        python,
        model,
        checkpoint,
        output,
        format,
        force,
        serve,
        port,
    }))
}

fn read_input(path: &OsStr) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let reader: Box<dyn Read> = if path == OsStr::new("-") {
        Box::new(io::stdin())
    } else {
        Box::new(File::open(Path::new(path))?)
    };
    let mut bytes = Vec::new();
    reader
        .take((MAX_INPUT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_INPUT_BYTES {
        return Err(
            invalid_input(&format!("input exceeds the {MAX_INPUT_BYTES}-byte limit")).into(),
        );
    }
    Ok(bytes)
}

fn resolve_python(explicit: Option<&OsStr>) -> Result<PathBuf, io::Error> {
    resolve_python_from(
        explicit.map(OsStr::to_os_string),
        env::var_os("IWS_MEDICAL_IMAGE_PYTHON"),
        env::var("CONDA_DEFAULT_ENV").ok(),
        env::var_os("CONDA_PREFIX"),
    )
}

fn resolve_python_from(
    explicit: Option<OsString>,
    configured: Option<OsString>,
    active_environment: Option<String>,
    conda_prefix: Option<OsString>,
) -> Result<PathBuf, io::Error> {
    if let Some(python) = explicit {
        return nonempty_path(python, "--python");
    }
    if let Some(python) = configured {
        return nonempty_path(python, "IWS_MEDICAL_IMAGE_PYTHON");
    }
    if active_environment.as_deref() == Some("pytorch_env")
        && let Some(prefix) = conda_prefix
    {
        let executable = if cfg!(windows) {
            "python.exe"
        } else {
            "bin/python"
        };
        return Ok(PathBuf::from(prefix).join(executable));
    }
    Err(invalid_input(
        "activate the existing Conda environment 'pytorch_env', set IWS_MEDICAL_IMAGE_PYTHON, or pass --python",
    ))
}

fn nonempty_path(path: OsString, source: &str) -> Result<PathBuf, io::Error> {
    if path.is_empty() {
        return Err(invalid_input(&format!("{source} must not be empty")));
    }
    Ok(PathBuf::from(path))
}

fn run_openmedical_inference(
    python: &Path,
    openmedical_root: &OsStr,
    image: &OsStr,
    model: &str,
    checkpoint: Option<&OsStr>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut image_file = File::open(Path::new(image))
        .map_err(|_| invalid_input("image file could not be opened"))?;
    let mut image_bytes = Vec::new();
    Read::by_ref(&mut image_file)
        .take((MAX_IMAGE_BYTES + 1) as u64)
        .read_to_end(&mut image_bytes)?;
    if image_bytes.len() > MAX_IMAGE_BYTES {
        return Err(invalid_input("image exceeds the 20 MiB limit").into());
    }
    run_openmedical_inference_bytes(python, openmedical_root, model, checkpoint, &image_bytes)
}

pub(crate) fn run_openmedical_inference_bytes(
    python: &Path,
    openmedical_root: &OsStr,
    model: &str,
    checkpoint: Option<&OsStr>,
    image_bytes: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if image_bytes.is_empty() || image_bytes.len() > MAX_IMAGE_BYTES {
        return Err(invalid_input("image bytes must be between 1 byte and 20 MiB").into());
    }
    let bridge = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("python")
        .join("openmedical_infer.py");
    let checkpoint = checkpoint.unwrap_or_else(|| OsStr::new(""));
    let mut child = Command::new(python)
        .arg(bridge)
        .arg(openmedical_root)
        .arg(model)
        .arg(checkpoint)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut child_stdin = child
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("Python bridge stdin was unavailable"))?;
    child_stdin.write_all(image_bytes)?;
    drop(child_stdin);
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let safe_detail = stderr
            .lines()
            .find_map(|line| line.strip_prefix("IWS_MEDICAL_ERROR: "))
            .unwrap_or("details withheld to protect local image and checkpoint paths")
            .to_owned();
        return Err(io::Error::other(format!(
            "OpenMedical inference bridge failed ({}): {safe_detail}",
            output.status,
        ))
        .into());
    }
    if output.stdout.is_empty() {
        return Err(invalid_input("OpenMedical inference returned no JSON result").into());
    }
    if output.stdout.len() > MAX_INPUT_BYTES {
        return Err(invalid_input(&format!(
            "OpenMedical result exceeds the {MAX_INPUT_BYTES}-byte limit"
        ))
        .into());
    }
    Ok(output.stdout)
}

fn write_output(path: Option<&OsStr>, force: bool, bytes: &[u8]) -> io::Result<()> {
    let Some(path) = path else {
        let mut stdout = io::stdout().lock();
        stdout.write_all(bytes)?;
        return stdout.flush();
    };

    let path = Path::new(path);
    if let Ok(metadata) = fs::symlink_metadata(path)
        && metadata.file_type().is_symlink()
    {
        return Err(invalid_input(
            "refusing to write through a symbolic-link output path",
        ));
    }

    let mut options = OpenOptions::new();
    options.write(true);
    if force {
        options.create(true).truncate(true);
    } else {
        options.create_new(true);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.flush()
}

fn aliases(input: &OsStr, output: &OsStr) -> io::Result<bool> {
    let input = Path::new(input).canonicalize()?;
    let output = Path::new(output);
    let output = if output.exists() {
        output.canonicalize()?
    } else {
        let file_name = output
            .file_name()
            .ok_or_else(|| invalid_input("output path must name a file"))?;
        let parent = output
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        canonical_child(parent, file_name)?
    };
    Ok(input == output)
}

fn canonical_child(parent: &Path, file_name: &OsStr) -> io::Result<PathBuf> {
    Ok(parent.canonicalize()?.join(file_name))
}

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn print_help() {
    println!(
        "Usage:\n\
         \x20 medical-image-graph --input <analysis.json|-> [options]\n\
         \x20 medical-image-graph --image <image> --openmedical-root <dir> [model options]\n\
        \x20 medical-image-graph --serve --openmedical-root <dir> [server options]\n\
         \n\
         Convert an OpenMedical CTAnalysisTool result into an IWS graph, or run\n\
        the existing OpenMedical inference locally through pytorch_env.\n\
         \n\
         Options:\n\
         \x20 -i, --input <path>   Input JSON file, or '-' to read standard input\n\
         \x20     --image <path>   Run local inference on an image\n\
         \x20     --openmedical-root <dir>  Read-only OpenMedical project root\n\
         \x20     --python <path>  Python executable inside pytorch_env\n\
         \x20     --model <id>     Supported profile: openmedical.convnext_tiny.v5\n\
         \x20     --checkpoint <path>  Optional local v5 checkpoint file\n\
        \x20     --serve          Start the loopback IWS browser workspace\n\
        \x20     --port <number>  Loopback UI port (default 8765)\n\
         \x20 -o, --output <path>  Output file; omit to write to standard output\n\
         \x20 -f, --format <type>  Output format: json (default) or dot\n\
         \x20     --force          Replace an existing output file\n\
         \x20 -h, --help           Show this help\n\
         \n\
         Without --python, inference uses IWS_MEDICAL_IMAGE_PYTHON or the active\n\
         pytorch_env interpreter. No environment or package is installed."
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_only_the_configured_pytorch_environment_by_default() {
        let error = resolve_python_from(None, None, Some("base".to_owned()), None)
            .expect_err("a different Conda environment must not be used");
        assert!(error.to_string().contains("pytorch_env"));

        let python = resolve_python_from(
            None,
            None,
            Some("pytorch_env".to_owned()),
            Some(OsString::from(r"D:\conda\envs\pytorch_env")),
        )
        .expect("pytorch_env should resolve its interpreter");
        assert_eq!(
            python,
            PathBuf::from(r"D:\conda\envs\pytorch_env\python.exe")
        );
    }

    #[test]
    fn explicit_python_overrides_environment_discovery() {
        let python = resolve_python_from(
            Some(OsString::from(r"D:\explicit\python.exe")),
            Some(OsString::from(r"D:\configured\python.exe")),
            Some("base".to_owned()),
            Some(OsString::from(r"D:\conda\envs\pytorch_env")),
        )
        .expect("explicit interpreter should be selected");
        assert_eq!(python, PathBuf::from(r"D:\explicit\python.exe"));
    }
}

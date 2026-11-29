import base64
import binascii
import contextlib
import io
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_REQUEST_BYTES = 30 * 1024 * 1024
MODEL_ID = "openmedical.convnext_tiny.v5"
MODEL_NAME = "OpenMedical ConvNeXt-Tiny v5"


def fail(message):
    sys.stderr.write(f"IWS_MEDICAL_ERROR: {message}\n")
    raise SystemExit(2)


def validate_project_root(project_root):
    if not project_root.is_dir():
        raise ValueError("OpenMedical project root is not an accessible directory.")


def validate_checkpoint(checkpoint_path):
    if checkpoint_path is not None and (
        len(str(checkpoint_path)) > 4096
        or any(ord(character) < 32 for character in str(checkpoint_path))
        or not checkpoint_path.is_file()
    ):
        raise ValueError("Selected model checkpoint is not a readable local file.")


def load_model(project_root, checkpoint_path):
    sys.path.insert(0, str(project_root.resolve()))
    with contextlib.redirect_stdout(io.StringIO()):
        from tools import get_ct_analysis_tool

        tool = get_ct_analysis_tool()
        model_info = tool.initialize(str(checkpoint_path) if checkpoint_path else None)
    return tool, model_info


def model_metadata(model_info):
    try:
        best_auc = float(model_info.get("best_auc", float("nan")))
    except (TypeError, ValueError):
        best_auc = float("nan")
    if not math.isfinite(best_auc):
        best_auc = None

    resolved_checkpoint = model_info.get("path")
    return {
        "model_id": MODEL_ID,
        "name": MODEL_NAME,
        "checkpoint_name": Path(resolved_checkpoint).name if resolved_checkpoint else None,
        "best_auc": best_auc,
        "epoch": model_info.get("epoch"),
        "stage": model_info.get("stage"),
        "device": model_info.get("device"),
        "temperature": model_info.get("temperature"),
        "image_size": model_info.get("image_size"),
        "num_classes": model_info.get("num_classes"),
    }


def decode_image(image_bytes):
    if not image_bytes:
        raise ValueError("No image data was received.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Input image exceeds the 20 MiB limit.")

    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Pillow is unavailable in the selected Python environment.") from error

    try:
        with Image.open(io.BytesIO(image_bytes)) as source_image:
            width, height = source_image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Input image exceeds the 25 megapixel limit.")
            return source_image.convert("RGB")
    except (Image.DecompressionBombError, OSError, ValueError) as error:
        raise ValueError(
            f"Input image could not be decoded ({type(error).__name__})."
        ) from error


def run_analysis(tool, image, model_info):
    with contextlib.redirect_stdout(io.StringIO()):
        result = tool.run_from_pil(image)
    result["model"] = model_metadata(model_info)
    return result


def run_once():
    if len(sys.argv) != 4:
        fail("invalid inference bridge arguments.")

    project_root = Path(sys.argv[1]).expanduser()
    model_id = sys.argv[2]
    checkpoint_path = Path(sys.argv[3]).expanduser() if sys.argv[3] else None
    if model_id != MODEL_ID:
        fail("unsupported OpenMedical model profile.")
    try:
        validate_project_root(project_root)
        validate_checkpoint(checkpoint_path)
        image_bytes = sys.stdin.buffer.read(MAX_IMAGE_BYTES + 1)
        image = decode_image(image_bytes)
        tool, model_info = load_model(project_root, checkpoint_path)
        result = run_analysis(tool, image, model_info)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        fail(f"OpenMedical inference failed ({type(error).__name__}).")

    try:
        encoded_result = json.dumps(result, allow_nan=False, separators=(",", ":"))
        sys.stdout.buffer.write(encoded_result.encode("utf-8"))
        sys.stdout.buffer.flush()
    except (TypeError, ValueError):
        fail("OpenMedical inference returned a non-JSON result.")


def worker_response(response):
    sys.stdout.write(json.dumps(response, allow_nan=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def run_worker():
    if len(sys.argv) != 3:
        fail("invalid persistent inference worker arguments.")

    project_root = Path(sys.argv[2]).expanduser()
    try:
        validate_project_root(project_root)
    except ValueError as error:
        fail(str(error))

    tool = None
    model_info = None
    model = None
    for line in sys.stdin.buffer:
        if len(line) > MAX_REQUEST_BYTES or not line.endswith(b"\n"):
            worker_response({"ok": False, "error": "Local inference request is too large."})
            continue
        try:
            request = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            worker_response({"ok": False, "error": "Local inference request is invalid."})
            continue
        if not isinstance(request, dict):
            worker_response({"ok": False, "error": "Local inference request is invalid."})
            continue

        operation = request.get("operation")
        if operation == "load_model":
            if request.get("model_id") != MODEL_ID:
                worker_response({"ok": False, "error": "Unsupported OpenMedical model profile."})
                continue
            checkpoint_value = request.get("checkpoint_path")
            if checkpoint_value is not None and not isinstance(checkpoint_value, str):
                worker_response({"ok": False, "error": "Selected model checkpoint is invalid."})
                continue
            checkpoint_path = Path(checkpoint_value).expanduser() if checkpoint_value else None
            try:
                validate_checkpoint(checkpoint_path)
                loaded_tool, loaded_info = load_model(project_root, checkpoint_path)
                loaded_model = model_metadata(loaded_info)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                tool = None
                model_info = None
                model = None
                worker_response({
                    "ok": False,
                    "error": f"OpenMedical model loading failed ({type(error).__name__}).",
                })
                continue
            tool = loaded_tool
            model_info = loaded_info
            model = loaded_model
            worker_response({"ok": True, "model": model})
            continue

        if operation == "analyze":
            if tool is None or model_info is None or model is None:
                worker_response({"ok": False, "error": "Load the OpenMedical model before analysis."})
                continue
            image_base64 = request.get("image_base64")
            if not isinstance(image_base64, str) or len(image_base64) > MAX_REQUEST_BYTES:
                worker_response({"ok": False, "error": "Image data is empty or malformed."})
                continue
            try:
                image_bytes = base64.b64decode(image_base64, validate=True)
                image = decode_image(image_bytes)
                analysis = run_analysis(tool, image, model_info)
            except (binascii.Error, ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                worker_response({
                    "ok": False,
                    "error": f"OpenMedical image analysis failed ({type(error).__name__}).",
                })
                continue
            worker_response({"ok": True, "analysis": analysis})
            continue

        worker_response({"ok": False, "error": "Unsupported local inference operation."})


if len(sys.argv) > 1 and sys.argv[1] == "--worker":
    run_worker()
else:
    run_once()

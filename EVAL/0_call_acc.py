import json
from pathlib import Path
import os,argparse
import ast
import queue
import signal
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import re
try:
    from code_quality import analyze_code_quality
    _QUALITY_AVAILABLE = True
except Exception:
    _QUALITY_AVAILABLE = False

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)
sys.path.append(os.path.join(_EVAL_DIR, "../utils"))
from quantization_checker import check_quantization_task
from correction_utils import impl_must_export_kernel, entry_name
from triton_validator import check_triton_validity


_REPO_DIR = os.path.normpath(os.path.join(_EVAL_DIR, ".."))
_device_locks = {}


from devices import parse_gpus as _parse_gpus_arg, resolve_gpu as _resolve_visible_gpu


_CALL_BOOTSTRAP = """
import os, runpy, sys
try:
    import torch
except ImportError:
    pass
else:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _run_isolated_subprocess(cmd, *, env, cwd, timeout):
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.communicate()
        raise

statis_path = os.path.join(_REPO_DIR, "data", "kernelbenchx_v1.json")
py_folder = os.path.join(_REPO_DIR, "data", "kernelbenchx")
py_interpreter = sys.executable


def extract_functions_and_imports(code):
    # Parse the code into an AST
    tree = ast.parse(code)
    
    functions = []
    imports = []

    # Walk through all nodes in the AST
    for node in ast.walk(tree):
        # Check if the node is a function definition
        if isinstance(node, ast.FunctionDef):
            functions.append(node.name)
        
        # Check if the node is an import statement
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # For 'import' and 'from ... import' statements, we store the original code text
            imports.append(ast.unparse(node))  # Using `unparse` for getting the code text

    return functions, imports

def clear_code(code: str) -> str:
    if not isinstance(code, str):
        raise ValueError("predict must be a string")
    code = code.strip()
    if code.startswith("```") and "\n" in code:
        code = code.split("\n", 1)[1]
    elif "```python" in code:
        code = code.split("```python", 1)[-1]
    if "```" in code:
        code = code.split("```", 1)[0]
    code = code.replace("<|im_end|>", "").replace("<|EOT|>", "")
    return code.split("#" * 146, 1)[0].strip()

def get_test(folder: str, files: list) -> list[str]:
    known = {Path(row["file"]).name: row["file"] for row in json.loads(Path(statis_path).read_text())}
    tests = []
    for filename in files:
        name = Path(filename).name
        if name not in known:
            raise ValueError(f"Unknown benchmark task: {filename!r}")
        path = Path(folder) / known[name]
        code = path.read_text().split("#" * 146)[-1]
        if "def test_" not in code:
            raise ValueError(f"Missing test harness in {path}")
        tests.append(code)
    return tests


def get_corresponding_files(instrus: list) -> list:
    infos = json.loads(Path(statis_path).read_text())
    files = []
    for instru in instrus:
        f = []
        if "Functional Description: " not in instru or "Wrapper Entry Information:" not in instru:
            raise ValueError("Cannot match instruction; provide a manifest file field")
        func = instru.split("Functional Description: ")[-1].split("Wrapper Entry Information:")[0].replace("\n", "")
        for item in infos:
            if func in item["description"].replace("\n", ""):
                f.append(item["file"])
        if len(f) != 1:
            raise ValueError("Ambiguous or unknown instruction; provide a manifest file field")
        files.append(f[0])
    assert len(files) == len(instrus)
    return files

def get_codes_from_py(path):
    """Extract code from a single .py file."""
    code = open(path, 'r', encoding='utf-8').read()
    if "#" * 146 in code:
        code = code.split("#" * 146)[0]
    filename = os.path.basename(path)
    return [code], [filename]

def get_codes_for_test(path):
    if path.endswith(".py"):
        codes, files = get_codes_from_py(path)
        tests = get_test(py_folder, files)
        return codes, tests, files
    
    if not path.endswith(".jsonl"):
        raise ValueError("Expected .py or .jsonl")
    data = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not data or not all(isinstance(r, dict) and "predict" in r for r in data):
        raise ValueError("Expected nonempty JSONL with a predict field on every row")
    if len({"file" in r for r in data}) != 1:
        raise ValueError("Use file on all rows or none")
    codes = [clear_code(item["predict"]) for item in data]

    if all("file" in item for item in data):
        files = [item["file"] for item in data]
        print("file")
    else:
        key = None
        for cand in ("instruction", "prompt", "query"):
            if cand in data[0]:
                key = cand
                break
        if key is None:
            raise ValueError("Missing file or instruction")
        print(key)
        files = get_corresponding_files([item[key] for item in data])
    
    # Only keep basenames (strip category directories).
    manifest = {row["file"] for row in json.loads(Path(statis_path).read_text())}
    for f in files:
        if not isinstance(f, str) or (f != os.path.basename(f) and f not in manifest):
            raise ValueError(f"Invalid manifest path: {f!r}")
    files = [os.path.basename(f) for f in files]
    tests = get_test(py_folder, files)
    # Mark empty predictions for later handling
    codes_with_empty_flag = [(c, c.strip() == "") for c in codes]
    return codes_with_empty_flag, tests, files

def run_script_on_gpu(script_content_tuple, test_content, file_name, tmp_dir, gpu_id):
    """
    Runs a given Python script on a specified GPU.
    script_content_tuple: (script_content, is_empty) tuple
    """
    script_content, is_empty = script_content_tuple
    os.makedirs(tmp_dir, exist_ok=True)
    temp_path = os.path.abspath(os.path.join(tmp_dir, file_name))
    os.makedirs(os.path.dirname(temp_path), exist_ok=True)

    try:
        # If prediction is empty, skip execution and report failure
        if is_empty:
            stderr = "Generation failed: empty prediction from model"
            print(f"=== Skipping {file_name}: {stderr} ===", flush=True)
            return False, file_name, "", stderr, {}
        
        # Check quantization implementation for quantization tasks
        is_quant_valid, quant_msg = check_quantization_task(script_content.split("#" * 146)[0], _normalize_filename(file_name))
        if not is_quant_valid:
            stderr = f"Quantization check failed: {quant_msg}"
            print(f"=== Quantization violation in {file_name}: {quant_msg} ===", flush=True)
            return False, file_name, script_content, stderr, {}

        stem = os.path.splitext(file_name)[0]
        impl = script_content.split("#" * 146)[0] if "#" * 146 in script_content else script_content
        ok_e, msg_e = impl_must_export_kernel(impl, stem)
        if not ok_e:
            print(f"=== Kernel entry check failed {file_name}: {msg_e} ===", flush=True)
            return False, file_name, script_content, msg_e, {}

        validity = check_triton_validity(impl, task=stem)
        if validity.get("is_suspect"):
            msg_v = f"Triton validity check failed: {validity.get('flags', [])}"
            print(f"=== Triton validity violation in {file_name}: {msg_v} ===", flush=True)
            return False, file_name, script_content, msg_v, {}

        # Bind aliases before the harness separator so performance imports see them too.
        entry = entry_name(stem)
        script_content = impl + f"\nif {entry!r} not in globals():\n    {entry} = globals().get({stem!r}, globals().get('kernel_function'))\n"
        with open(temp_path, "w") as temp_file:
            temp_file.write(script_content + "\n" + "#" * 146 + "\n" + test_content)

        # Set GPU device and IEEE FP32 parity for execution
        assigned_gpu = _resolve_visible_gpu(gpu_id)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = assigned_gpu
        env["TRITON_F32_DEFAULT"] = "ieee"

        timeout_s = int(os.environ.get("KERNELBENCHX_CALL_TIMEOUT", "180"))
        with _device_locks.setdefault(assigned_gpu, threading.Lock()):
            try:
                rc, stdout_text, stderr_text = _run_isolated_subprocess(
                    [py_interpreter, "-c", _CALL_BOOTSTRAP, temp_path],
                    env=env,
                    cwd=_REPO_DIR,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                stderr = f"TIMEOUT: killed {file_name} after {timeout_s} seconds"
                print(f"=== Timeout for {file_name} on GPU {assigned_gpu}: {stderr} ===", flush=True)
                return False, file_name, script_content, stderr, {}

        success = rc == 0  # Determine if execution was successful

        # Output execution results
        print(f"=== Output for {file_name} on GPU {assigned_gpu} ===", flush=True)
        print(stdout_text, flush=True)

        print(f"=== Errors for {file_name} on GPU {assigned_gpu} ===", flush=True)
        print(stderr_text, flush=True)

        stderr = stderr_text[-2000:] if stderr_text else ""
        quality = analyze_code_quality(temp_path) if (success and _QUALITY_AVAILABLE) else {}
        return success, file_name, script_content, stderr, quality

    finally:
        pass

def _normalize_filename(filename):
    """Convert bare filename to full path using metadata"""
    metadata = json.loads(Path(statis_path).read_text())
    basename = os.path.basename(filename)
    for item in metadata:
        if os.path.basename(item["file"]) == basename:
            return item["file"]
    return filename

def run_code_parallel(pred, test, files, tmp_dir="temp", gpus=[0, 1, 2, 3, 4, 5, 6, 7], delete=False, result_jsonl=None):
    """
    Runs code in parallel across multiple GPUs, ensuring each GPU runs one script at a time.
    """
    os.makedirs(tmp_dir, exist_ok=True)
    if not files or len(set(files)) != len(files):
        raise ValueError("Empty submission or duplicate task names")
    total_scripts = len(pred)
    correct_count = 0
    ok_save_files = []
    results = []
    gpu_pool = queue.Queue()
    for g in gpus:
        gpu_pool.put(g)

    def _dispatch(p_item, t_item, f_item):
        g = gpu_pool.get()
        try:
            return run_script_on_gpu(p_item, t_item, f_item, tmp_dir, g)
        finally:
            gpu_pool.put(g)

    with ThreadPoolExecutor(max_workers=max(1, len(gpus))) as executor:
        future_to_file = {
            executor.submit(_dispatch, p, t, f): f
            for p, t, f in zip(pred, test, files)
        }

        for future in as_completed(future_to_file):
            file_name = future_to_file[future]
            try:
                success, fname, code, stderr, quality = future.result()
                # Always write normalized full paths (with category directories).
                normalized_fname = _normalize_filename(fname)
                results.append({"file": normalized_fname, "ok": success, "code": code, "stderr": stderr, "code_quality": quality})
                if success:
                    correct_count += 1
                    ok_save_files.append(fname)
            except Exception as e:
                print(f"Error processing {file_name}: {e}", flush=True)
                normalized_fname = _normalize_filename(file_name)
                results.append({"file": normalized_fname, "ok": False, "code": "", "stderr": str(e), "code_quality": {}})

    if delete:
        ok_set = set(ok_save_files)
        for root, _, filenames in os.walk(tmp_dir):
            for file in filenames:
                rel_path = os.path.relpath(os.path.join(root, file), tmp_dir)
                if rel_path in ok_set:
                    continue
                try:
                    os.remove(os.path.join(root, file))
                    print(f"Deleted {rel_path}")
                except Exception as e:
                    print(f"Error deleting {rel_path}: {e}")
    # Calculate and print the correct execution rate
    correct_rate = (correct_count / total_scripts) * 100
    print(f"\nCorrect execution rate: {correct_rate:.2f}%", flush=True)
    print(ok_save_files)
    
    if result_jsonl:
        os.makedirs(os.path.dirname(result_jsonl) or ".", exist_ok=True)
        with open(result_jsonl, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return results

def call_4folder(folder, tgt_folder, gpus=[0, 1, 2, 3, 4, 5, 6, 7], result_jsonl=None):
    # One batch ensures duplicates across folders cannot overwrite each other.
    predictions, tests, names = [], [], []
    for source in sorted(Path(folder).rglob("*")):
        if source.is_file() and source.suffix in (".py", ".jsonl"):
            codes, cases, files = get_codes_for_test(str(source))
            if source.suffix == ".py":
                codes = [(c, not c.strip()) for c in codes]
            predictions.extend(codes)
            tests.extend(cases)
            names.extend(files)
    return run_code_parallel(predictions, tests, names, tmp_dir=tgt_folder,
                             delete=True, gpus=gpus, result_jsonl=result_jsonl)


def call_4file(path, tgt_path, gpus=[0], result_jsonl=None):
    pred, test, files = get_codes_for_test(path)
    # get_codes_for_test() returns a list[str] for .py input, but run_script_on_gpu()
    # expects each pred item to be a (script_content, is_empty) tuple.
    if len(pred) > 0 and isinstance(pred[0], str):
        pred = [(c, str(c).strip() == "") for c in pred]
    run_code_parallel(pred, test, files, tmp_dir=tgt_path, delete=True, gpus=gpus, result_jsonl=result_jsonl)
    basename = os.path.basename(path).replace('.jsonl', '').replace('.py', '')
    print(f"Above is call test for {basename}")
    print("===="*40)

def main():
    parser = argparse.ArgumentParser(description="Call Triton-G operator.")
    parser.add_argument('--source', type=str, required=True, help="Source directory or jsonl file for test.")
    parser.add_argument('--target', type=str, required=True, help="Target directory to save the output.")
    parser.add_argument('--GPUs', type=str, required=True, help="number of GPUs available.")
    parser.add_argument('--result_jsonl', type=str, default=None, help="Path to output structured results.")

    args = parser.parse_args()
    gpus = _parse_gpus_arg(args.GPUs)
    
    if os.path.isdir(args.source):
        call_4folder(args.source, args.target, gpus, args.result_jsonl)
    else:
        if not os.path.isfile(args.source):
            parser.error(f"Source does not exist: {args.source}")
        call_4file(args.source, args.target, gpus, args.result_jsonl)


if __name__ == "__main__":
    main()

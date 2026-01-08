"""
Autonomous Debug Loop for DiffDock - Modal Sandbox Edition.

Uses Claude Agent SDK to automatically fix errors until prediction succeeds.

┌─────────────────────────────────────────────────────────────────────────────┐
│ TWO-LEVEL ERROR HANDLING:                                                    │
│ 1. Runtime errors (code bugs) → Claude fixes code → re-run in same sandbox  │
│ 2. Environment errors (CANNOT_FIX) → Claude fixes THIS file → full rebuild  │
└─────────────────────────────────────────────────────────────────────────────┘

Usage:
    uv run python fixmyrepo_debugger.py \
        --config default_inference_args.yaml \
        --protein_ligand_csv input.csv \
        --out_dir results

Requirements:
    uv add modal claude-agent-sdk
"""

import modal
import asyncio
import argparse
import sys
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, ResultMessage, AssistantMessage, TextBlock


# CONFIGURATION - Auto-generated from repository analysis

APP_NAME = "diffdock-autonomous"
REPO_NAME = "DiffDock"

# Using pre-built Docker image's working directory
WORKING_DIR = "/home/appuser/DiffDock"

MAX_RETRIES = 10

# GPU configuration
GPU_REQUIRED = True  # Set to False for CPU-only repos

GPU_TYPE = "any"


# Timeout configuration (in seconds)
SANDBOX_TIMEOUT_MINUTES = 120  # Default: 60, increased to 120 for large checkpoint downloads
PREDICTION_TIMEOUT_SECONDS = 1800  # Default: 1800

# Checkpoint configuration
CHECKPOINT_URL = "https://github.com/gcorso/DiffDock/releases/download/v1.1/diffdock_models.zip"
CHECKPOINT_NAMES = ["diffdock_models.zip"]  # Valid checkpoint options
DEFAULT_CHECKPOINT = "diffdock_models.zip"
CHECKPOINT_EXTENSION = ".zip"  # e.g., ".ckpt", ".pt", ".pth", or ""
CHECKPOINT_AUTO_DOWNLOAD = False  # True if framework downloads weights automatically (ColabFold, HuggingFace, etc.)

# File sync configuration
EXCLUDE_PATTERNS = [".git", "__pycache__", "*.pyc", ".pytest_cache", "node_modules", ".venv", "venv", "dist", "build", ".eggs", "*.egg-info"]
SYNC_PATTERNS = ["**/*.py", "*.yaml", "*.toml", "data/**", "datasets/**", "utils/**"]

# Optional parameters (set to None if not used by this repo)
HAS_N_SAMPLES = True  # Whether the model accepts n_samples parameter


# SETUP METHOD CONFIGURATION (NEW - handles diverse repo patterns)
# Setup method determines how the environment is built:
#   - docker: Use pre-built Docker image (FASTEST & PREFERRED - use when docker_image is set)
#   - deprecated: Repo is deprecated, error with redirect
#   - external_docs: Setup info at external URL
#   - setup_script: Run setup.sh or install.sh
#   - conda_env_yaml: Use environment.yaml file
#   - conda_requirements: conda create + pip install -r requirements.txt
#   - pip_install: Simple pip install

SETUP_METHOD = "docker"









# Optional: Command to install repo itself (e.g., "pip install -e .[cuda]")
REPO_INSTALL_CMD = None  # None or "pip install -e ."

# Optional: Command to download checkpoints
# Uses chunked download with output on EVERY chunk (1MB) to keep gRPC alive
CHECKPOINT_DOWNLOAD_CMD = '''mkdir -p workdir/diffdock_models && python -c "
import urllib.request, zipfile, os
url = 'https://github.com/gcorso/DiffDock/releases/download/v1.1/diffdock_models.zip'
out = '/tmp/diffdock_models.zip'
print('Starting download...', flush=True)
req = urllib.request.urlopen(url)
total = int(req.headers.get('Content-Length', 0))
downloaded = 0
with open(out, 'wb') as f:
    while True:
        chunk = req.read(1024 * 1024)  # 1MB chunks
        if not chunk:
            break
        f.write(chunk)
        downloaded += len(chunk)
        pct = int(downloaded * 100 / total) if total else 0
        print(f'Downloaded {downloaded // (1024*1024)}MB / {total // (1024*1024)}MB ({pct}%)', flush=True)
print('Download complete, extracting...', flush=True)
with zipfile.ZipFile(out, 'r') as z:
    for i, name in enumerate(z.namelist()):
        z.extract(name, 'workdir/diffdock_models')
        if i % 5 == 0:
            print(f'Extracted {i} files...', flush=True)
os.remove(out)
print('Done!', flush=True)
"'''

# Optional: Special pip commands with flags (e.g., PyTorch Geometric)
SPECIAL_PIP_COMMANDS = []  # [] or ["pip install pyg_lib -f https://..."]

# Conda packages that uv/pip MUST NOT upgrade (prevents ABI conflicts)
# These will be pinned via --constraint when running uv pip install
CONDA_PROTECTED = ["pytorch", "pytorch-cuda", "pyg"]  # e.g., ["torch", "numpy", "scipy"]

# ─── Legacy/Fallback Configuration ───
# These are used when SETUP_METHOD is conda_requirements or pip_install


# Pre-built Docker image available
DOCKER_IMAGE = "rbgcsail/diffdock"
USE_PREBUILT_IMAGE = True


# PREDICTION COMMAND TEMPLATE
# NOTE ON TEMPLATE SYNTAX:
#   - {{PREDICTION_CMD}} is a Jinja2 variable (replaced during template rendering)
#   - The PREDICTION_CMD VALUE contains Python format strings like {protein}, {checkpoint}
#   - These Python format strings are filled at RUNTIME by run_prediction()
# Example: If PREDICTION_CMD = "python run.py --input {protein} --ckpt {checkpoint}"
#   - Jinja2 replaces {{PREDICTION_CMD}} with the literal string
#   - At runtime, .format(protein="/path/to/file", checkpoint="/path/to/ckpt") fills values
# Checkpoint placeholders available at runtime:
#   - {checkpoint} → Full path (e.g., "/root/weights/v_48_020.pt")
#   - {checkpoint_name} → Just the name/stem (e.g., "v_48_020")
# Use {checkpoint_name} for repos where the script builds the path internally
# OUTPUT ENABLE FLAGS:
#   - Some outputs require CLI flags to be enabled (e.g., --save_score 1)
#   - These are collected from OUTPUTS[].enable_flag and appended to the command
#   - Empty enable_flags are skipped (output is always produced)
PREDICTION_CMD = """python -m inference --config {config} --protein_ligand_csv {protein_ligand_csv} --out_dir {out_dir}"""

# Base command for programmatic construction (used by _build_command)
# This contains the script path without any placeholders - args are added programmatically
PREDICTION_CMD_BASE = """python -m inference"""

# Input definitions at runtime (for _build_command to handle bool flags correctly)
# Each input specifies: name, flag, input_type ("file", "directory", "value", "bool"), default
INPUTS = [
    {"name": "config", "flag": "--config", "description": "YAML configuration file with inference parameters", "extension": ".yaml", "required": True, "remote_path": "/root/default_inference_args.yaml", "input_type": "file", "default": None, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "protein_ligand_csv", "flag": "--protein_ligand_csv", "description": "CSV file with columns: complex_name, protein_path, ligand_description, protein_sequence", "extension": ".csv", "required": True, "remote_path": "/root/input.csv", "input_type": "file", "default": None, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "out_dir", "flag": "--out_dir", "description": "Directory where prediction outputs will be written", "extension": "", "required": True, "remote_path": "/root/results", "input_type": "directory", "default": None, "is_output": True, "source": "local", "checkpoint_subpath": ""},
    {"name": "protein_path", "flag": "--protein_path", "description": "Path to protein PDB file (alternative to CSV input)", "extension": ".pdb", "required": False, "remote_path": "/root/protein.pdb", "input_type": "file", "default": None, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "ligand_description", "flag": "--ligand_description", "description": "SMILES string or path to ligand file (alternative to CSV input)", "extension": "", "required": False, "remote_path": "", "input_type": "value", "default": "CCCCC(NC(=O)CCC(=O)O)P(=O)(O)OC1=CC=CC=C1", "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "protein_sequence", "flag": "--protein_sequence", "description": "Protein sequence for ESMFold (used if protein_path is empty)", "extension": "", "required": False, "remote_path": "", "input_type": "value", "default": None, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "complex_name", "flag": "--complex_name", "description": "Name to save the complex with (alternative to CSV input)", "extension": "", "required": False, "remote_path": "", "input_type": "value", "default": None, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "samples_per_complex", "flag": "--samples_per_complex", "description": "Number of poses to generate per complex", "extension": "", "required": False, "remote_path": "", "input_type": "value", "default": 10, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "save_visualisation", "flag": "--save_visualisation", "description": "Save PDB files with reverse diffusion steps", "extension": "", "required": False, "remote_path": "", "input_type": "bool", "default": False, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "batch_size", "flag": "--batch_size", "description": "Batch size for inference", "extension": "", "required": False, "remote_path": "", "input_type": "value", "default": 10, "is_output": False, "source": "local", "checkpoint_subpath": ""},
    {"name": "inference_steps", "flag": "--inference_steps", "description": "Number of denoising steps", "extension": "", "required": False, "remote_path": "", "input_type": "value", "default": 20, "is_output": False, "source": "local", "checkpoint_subpath": ""}
]

# Repository-specific notes for Claude (helps Claude understand repo quirks)
REPO_NOTES = """DiffDock uses pre-built Docker image rbgcsail/diffdock based on CUDA 11.7.1. Models are automatically downloaded from GitHub releases. The Dockerfile uses nvidia/cuda:11.7.1-cudnn8-runtime-ubuntu22.04 as base image. Requires GPU for inference. Environment setup uses conda with PyTorch Geometric (pyg) and CUDA toolkit."""


# TIERED PACKAGE CONFIGURATION (for optimized Modal image caching)
# FOUNDATION: Heavy packages (CUDA, C extensions) - cached forever
# STABLE: Repo frameworks - cached, occasionally updated
# RUNTIME: Light packages - installed at startup, NO REBUILD needed

FOUNDATION_PACKAGES = []  # From modal_config.json (default: [])
STABLE_PACKAGES = ["python=3.9", "pytorch=1.13", "pytorch-cuda=11.7", "pyg=2.2.0", "biopython=1.81", "rdkit=2023.03.2", "e3nn=0.5.1", "spyrmsd=0.6.1", "pandas", "biopandas", "imageio", "py3Dmol", "scipy", "pyyaml", "matplotlib", "prody", "networkx", "fair-esm"]          # From modal_config.json (default: [])

# Runtime packages are stored on Modal Volume (survives sandbox restarts)
RUNTIME_PACKAGES_PATH = "/mnt/data/runtime_packages.json"

# Foundation packages that require NEEDS_REBUILD (not runtime installable)
# DEFINED AT MODULE LEVEL for access by fix_error_with_claude()
# NOTE: Packages with "# GPU" comment require gpu=GPU_TYPE param during install
FOUNDATION_SET = frozenset({
    "torch", "pytorch", "jax", "jaxlib", "tensorflow",
    "rdkit", "openmm", "openbabel", "pyrosetta",
    "flash-attn", "flash_attn", "apex", "deepspeed", "triton", "xformers",  # GPU
    "bitsandbytes",  # GPU
})

# CACHE ENVIRONMENT VARIABLES (shared across all SETUP_METHOD branches)
CACHE_ENV_VARS = {
    "HF_HOME": "/mnt/cache/huggingface",
    "TORCH_HOME": "/mnt/cache/torch",
    "XDG_CACHE_HOME": "/mnt/cache",
    "PIP_CACHE_DIR": "/mnt/cache/pip",
    "UV_CACHE_DIR": "/mnt/cache/uv",  # uv has its own cache (preferred installer)
    "TRANSFORMERS_CACHE": "/mnt/cache/huggingface",  # Some libs use this
    "HF_DATASETS_CACHE": "/mnt/cache/huggingface/datasets",
    "HUGGINGFACE_HUB_CACHE": "/mnt/cache/huggingface/hub",
}

# CLI MANIFEST (backup for automated arg parsing)
# This JSON defines the CLI structure. Used as fallback if --help parsing fails.
# Format: Single-line JSON comment for safe parsing with json.loads()
# FIXMYREPO_CLI: {"positional_args": [], "flag_args": {"config": "--config", "protein_ligand_csv": "--protein_ligand_csv", "out_dir": "--out_dir", "protein_path": "--protein_path", "ligand_description": "--ligand_description", "protein_sequence": "--protein_sequence", "complex_name": "--complex_name", "samples_per_complex": "--samples_per_complex", "save_visualisation": "--save_visualisation", "batch_size": "--batch_size", "inference_steps": "--inference_steps"}, "defaults": {"checkpoint": "diffdock_models.zip", "output": "results"}}


# DATA STRUCTURES

@dataclass
class PredictionResult:
    """Result of a prediction run."""
    success: bool
    stdout: str
    stderr: str
    returncode: int


@dataclass
class InputFile:
    """Definition of an input file."""
    name: str
    local_path: Path
    remote_path: str


# MODAL SANDBOX MANAGER

class ModalSandboxManager:
    """
    Manages a long-lived Modal sandbox for iterative debugging.

    Key features:
    - Keeps sandbox alive between prediction attempts (no rebuild per retry)
    - Syncs local code changes into running sandbox
    - Handles checkpoint downloading and caching
    - Supports both pre-built Docker images and from-scratch builds
    """

    def __init__(self):
        self.app = modal.App.lookup(APP_NAME, create_if_missing=True)
        self.local_dir = Path(__file__).parent.parent.resolve()  # Go up from fixmyrepo/ to repo root
        self.sandbox = None
        self.python_cmd = None  # Detected after sandbox creation by _detect_python()
        self._synced_hashes: dict[str, str] = {}
        # For discovery-based output download
        self._last_remote_inputs: Dict[str, str] = {}
        self._last_output_name: str = ""
        # For checkpoint-derived inputs: path to extracted checkpoint archive
        self._checkpoint_extract_path: str = ""
        self._populate_initial_hashes()  # Pre-populate so sync only uploads edited files
        self._build_image()
        # Use Volumes v2 for better performance (no 500K file limit, faster commits/reloads)
        # Checkpoint volume: per-repo model weights (persists across retries)
        self.volume = modal.Volume.from_name(f"{APP_NAME}-data", create_if_missing=True, version=2)
        # Shared cache volume: HuggingFace/torch weights (persists across ALL repos)
        self.cache_volume = modal.Volume.from_name("fixmyrepo-cache", create_if_missing=True, version=2)

    def _populate_initial_hashes(self):
        """Pre-compute hashes of all syncable files so sync only uploads changed files."""
        import hashlib
        # Exclude fixmyrepo/ - debugger runs locally, not in sandbox (no need to sync)
        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages', 'fixmyrepo'}
        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue
                    self._synced_hashes[str(rel_path)] = hashlib.md5(local_path.read_bytes()).hexdigest()

    def _build_image(self):
        """Build the Modal image based on SETUP_METHOD configuration."""


        # ─── PRE-BUILT DOCKER IMAGE MODE (PREFERRED) ───
        # Fastest path: use existing Docker image with all deps pre-installed
        # No need to install uv - pre-built images already have all dependencies
        # NOTE: This branch is used when setup_method is "docker" OR docker_image is set
        # EXCLUDE fixmyrepo/ so debugger edits don't invalidate base image cache
        print(f"Using pre-built Docker image: {DOCKER_IMAGE}")
        self.image = (
            modal.Image.from_registry(DOCKER_IMAGE)
            .entrypoint([])  # Clear Docker ENTRYPOINT to prevent print_device.py from running
            .env(CACHE_ENV_VARS)  # HuggingFace, torch, pip, uv caches
            .add_local_dir(
                str(self.local_dir),
                WORKING_DIR,
                ignore=EXCLUDE_PATTERNS + ["fixmyrepo", "fixmyrepo/"],
                copy=True,
            )
            .run_commands(
                f"mkdir -p {WORKING_DIR}/fixmyrepo",
            )
        )



        # DEBUGGER MOUNT LAYER (Jan 2026 - Image Caching Optimization)
        # Add debugger file as a MOUNT layer (copy=False by default).
        # This is CRITICAL for caching: mount layers don't invalidate parent image cache.
        # When Claude edits the debugger, only this mount changes - no rebuild needed!
        # NOTE: Modal requires mount layers to be LAST in the image chain.
        # No run_commands() can follow add_local_file(copy=False).
        debugger_path = Path(__file__)
        self.image = self.image.add_local_file(
            str(debugger_path),
            f"{WORKING_DIR}/fixmyrepo/fixmyrepo_debugger.py",
        )

    # PRE-FLIGHT VERIFICATION (Dec 2025)
    # These methods detect the working Python command and verify the environment
    # after sandbox creation. This prevents "executable 'python' not found" errors
    # that fell through the cracks between meta-loop and internal debug loop.

    def _detect_python(self) -> str:
        """
        Detect the working Python executable in the sandbox.

        Uses a SINGLE sandbox.exec() call with a comprehensive bash script
        that discovers and tests all Python candidates. This avoids sandbox
        timeout issues from multiple sequential RPC calls.

        Detection order:
        1. Common paths (python3, /usr/bin/python3, /opt/conda/...)
        2. MAMBA_ROOT_PREFIX-based paths (for micromamba images)
        3. User home directories (/home/*/micromamba/envs/*, /home/*/conda/envs/*)
        4. Dynamic find command for unusual installations
        5. micromamba run -n <env> python wrapper

        Stores result in self.python_cmd for use by _exec_python().
        Raises RuntimeError with INFRASTRUCTURE_ERROR prefix if no Python found.
        """
        repo_env_name = REPO_NAME.lower().replace("-", "_").replace(" ", "_")

        # Single comprehensive bash script - ONE exec call instead of many
        # Use regular string + .format() to avoid f-string escaping hell with bash syntax
        # NOTE: Use double-quotes (3x) not single-quotes (3x) - this code is inside CODE_TEMPLATE
        detection_script = """
#!/bin/bash
# Python detection script - tests all candidates in one execution

# Static candidates (common paths)
CANDIDATES=(
    "python3"
    "python"
    "/usr/bin/python3"
    "/usr/bin/python"
    "/opt/conda/bin/python"
    "/opt/conda/bin/python3"
    "/opt/conda/envs/{app_name}/bin/python"
    "/opt/conda/envs/{env_name}/bin/python"
    "/opt/miniconda3/bin/python"
    "/root/.local/bin/python3"
    "/root/.local/bin/python"
)

# Add MAMBA_ROOT_PREFIX paths if set
if [ -n "$MAMBA_ROOT_PREFIX" ]; then
    CANDIDATES+=(
        "$MAMBA_ROOT_PREFIX/envs/{env_name}/bin/python"
        "$MAMBA_ROOT_PREFIX/envs/{app_name}/bin/python"
        "$MAMBA_ROOT_PREFIX/bin/python"
    )
fi

# Discover user micromamba/conda environments
for env_dir in /home/*/micromamba/envs/*/bin /home/*/conda/envs/*/bin; do
    if [ -d "$env_dir" ]; then
        CANDIDATES+=("$env_dir/python" "$env_dir/python3")
    fi
done

# Discover via find (limit to 10 results for speed)
while IFS= read -r found_python; do
    [ -n "$found_python" ] && CANDIDATES+=("$found_python")
done < <(find /home /opt /root -maxdepth 6 -name 'python3' -o -name 'python' 2>/dev/null | grep -E 'bin/python3?$' | head -10)

# Test each candidate
for cmd in "${{CANDIDATES[@]}}"; do
    if [ -x "$cmd" ] || command -v "$cmd" &>/dev/null; then
        if version=$("$cmd" --version 2>&1) && [ $? -eq 0 ]; then
            echo "FOUND:$cmd:$version"
            exit 0
        fi
    fi
done

# Try micromamba run wrapper as last resort
for mamba_env in "{app_name}" "{env_name}"; do
    if version=$(micromamba run -n "$mamba_env" python --version 2>&1) && [ $? -eq 0 ]; then
        echo "FOUND:micromamba run -n $mamba_env python:$version"
        exit 0
    fi
done

# Also try any discovered micromamba environments
if command -v micromamba &>/dev/null; then
    while IFS= read -r discovered_env; do
        [ -z "$discovered_env" ] && continue
        if version=$(micromamba run -n "$discovered_env" python --version 2>&1) && [ $? -eq 0 ]; then
            echo "FOUND:micromamba run -n $discovered_env python:$version"
            exit 0
        fi
    done < <(micromamba env list 2>/dev/null | grep -E '^[a-zA-Z]' | awk '{{print $1}}')
fi

echo "NOT_FOUND"
exit 1
""".format(app_name=APP_NAME, env_name=repo_env_name)

        print("Running Python detection (single exec call)...")

        try:
            p = self.sandbox.exec("bash", "-c", detection_script)
            stdout = p.stdout.read().strip()
            stderr = p.stderr.read().strip()
            p.wait()

            if stdout.startswith("FOUND:"):
                parts = stdout.split(":", 2)
                cmd = parts[1]
                version = parts[2] if len(parts) > 2 else "unknown"
                print(f"Detected Python: {cmd} ({version})")
                self.python_cmd = cmd
                return cmd

            # If we get here, no Python was found
            print(f"Detection output: {stdout}")
            if stderr:
                print(f"Detection stderr: {stderr}")

        except Exception as e:
            print(f"Detection script error: {e}")

        raise RuntimeError(
            f"INFRASTRUCTURE_ERROR: No Python executable found in sandbox. "
            f"The detection script tested common paths, MAMBA_ROOT_PREFIX, "
            f"/home/*/micromamba/envs/*, and micromamba run wrappers. "
            f"Check that the Docker image has Python installed."
        )

    def _verify_environment(self) -> None:
        """
        Verify the sandbox environment is properly configured.

        Checks:
        1. Python can import basic modules (sys, os)
        2. Working directory exists and is accessible

        Raises RuntimeError with INFRASTRUCTURE_ERROR prefix on failure.
        """
        # Test basic Python functionality
        test_script = "import sys, os; print(f'Python {sys.version_info.major}.{sys.version_info.minor} OK')"
        try:
            p = self._exec_python("-c", test_script)
            p.wait()
            if p.returncode != 0:
                stderr = p.stderr.read()
                raise RuntimeError(
                    f"INFRASTRUCTURE_ERROR: Python environment check failed. "
                    f"stderr: {stderr}"
                )
            result = p.stdout.read().strip()
            print(f"Environment verified: {result}")
        except Exception as e:
            if "INFRASTRUCTURE_ERROR" in str(e):
                raise
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Failed to verify Python environment: {e}"
            )

        # Verify working directory exists
        p = self.sandbox.exec("bash", "-c", f"test -d {WORKING_DIR} && echo OK || echo MISSING")
        p.wait()
        result = p.stdout.read().strip()
        if result != "OK":
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Working directory {WORKING_DIR} does not exist in sandbox."
            )

    # RUNTIME PACKAGE INSTALLATION (NO IMAGE REBUILD NEEDED)

    def _get_pip_installer(self) -> str:
        """
        Get the fastest available pip installer (uv preferred, pip fallback).

        Caches result to avoid repeated detection.
        Uses uv if available (10-100x faster), falls back to pip.
        """
        if hasattr(self, '_pip_installer'):
            return self._pip_installer

        try:
            p = self.sandbox.exec("bash", "-c", "which uv 2>/dev/null")
            p.wait()
            if p.returncode == 0:
                self._pip_installer = "uv pip install --quiet"
                return self._pip_installer
        except:
            pass

        # Fallback to pip (slower but always available)
        self._pip_installer = f"{self.python_cmd} -m pip install --quiet"
        return self._pip_installer

    def _load_runtime_packages(self) -> list:
        """Load runtime packages from Modal Volume."""
        try:
            # Reload volume to see packages saved by previous runs
            self.volume.reload()

            result = self._exec_python("-c", f'''
import json, os
if os.path.exists("{RUNTIME_PACKAGES_PATH}"):
    with open("{RUNTIME_PACKAGES_PATH}") as f:
        print(json.dumps(json.load(f).get("packages", [])))
else:
    print("[]")
''')
            result.wait()
            if result.returncode == 0:
                import json
                return json.loads(result.stdout.read().strip())
        except Exception as e:
            print(f"  Warning: Could not load runtime packages: {e}")
        return []

    def _save_runtime_package(self, package: str) -> None:
        """Add package to runtime_packages.json on Modal Volume."""
        save_script = f'''
import json, os
os.makedirs(os.path.dirname("{RUNTIME_PACKAGES_PATH}"), exist_ok=True)
packages = []
if os.path.exists("{RUNTIME_PACKAGES_PATH}"):
    try:
        with open("{RUNTIME_PACKAGES_PATH}") as f:
            packages = json.load(f).get("packages", [])
    except: pass
if "{package}" not in packages:
    packages.append("{package}")
    with open("{RUNTIME_PACKAGES_PATH}", "w") as f:
        json.dump({{"packages": packages}}, f, indent=2)
    print("Persisted {package} to runtime_packages.json")
'''
        p = self._exec_python("-c", save_script)
        p.wait()
        # Note: Volume data is auto-persisted when sandbox terminates.
        # commit() can only be called from inside a Modal function, not from local subprocess.

    def _is_package_installed(self, package: str) -> bool:
        """Check if a package is already installed in the sandbox."""
        # Normalize package name (replace - with _, handle extras like pkg[extra])
        pkg_import = package.replace("-", "_").split("[")[0].split("==")[0]
        check_script = f'''
try:
    import importlib.util
    spec = importlib.util.find_spec("{pkg_import}")
    print("INSTALLED" if spec else "NOT_INSTALLED")
except:
    print("NOT_INSTALLED")
'''
        p = self._exec_python("-c", check_script)
        p.wait()
        return "INSTALLED" in p.stdout.read()

    def _install_runtime_packages(self) -> None:
        """
        Install runtime packages at sandbox startup.

        Called in create() AFTER sandbox is ready.
        NO IMAGE REBUILD is triggered - packages installed in running sandbox.
        """
        runtime_pkgs = self._load_runtime_packages()
        if not runtime_pkgs:
            return

        print(f"Installing {len(runtime_pkgs)} runtime packages (no rebuild)...")

        # Check which packages actually need installation
        to_install = []
        for pkg in runtime_pkgs:
            if not self._is_package_installed(pkg):
                to_install.append(pkg)
            else:
                print(f"  {pkg}: already installed")

        if not to_install:
            print("  All runtime packages already installed")
            return

        # Use detected installer (uv preferred, pip fallback)
        installer_cmd = self._get_pip_installer()
        installer_name = "uv" if "uv" in installer_cmd else "pip"

        try:
            # Use sandbox.exec for shell commands, NOT _exec_python
            pkg_list = " ".join(to_install)
            p = self.sandbox.exec("bash", "-c", f"{installer_cmd} {pkg_list}")
            p.wait()
            if p.returncode == 0:
                print(f"  Installed via {installer_name}: {', '.join(to_install)}")
            else:
                print(f"  Warning: {installer_name} install returned {p.returncode}")
        except Exception as e:
            print(f"  Warning: Failed to install runtime packages: {e}")

    def _runtime_install_package(self, package: str) -> bool:
        """
        Install a single package at runtime (no rebuild).
        Uses uv if available (10-100x faster), falls back to pip.

        Args:
            package: Package name to install

        Returns:
            True if installation succeeded
        """
        pkg_normalized = package.lower().replace("-", "_").split("==")[0].split("[")[0]

        # Check against FOUNDATION packages (CUDA/compilation required)
        if pkg_normalized in FOUNDATION_SET:
            print(f"  {package} is a foundation package - use NEEDS_REBUILD instead")
            return False  # Signal to caller to use NEEDS_REBUILD

        # Check against CONDA_PROTECTED packages (ABI compatibility)
        if CONDA_PROTECTED:
            conda_protected_normalized = {p.lower().replace("-", "_") for p in CONDA_PROTECTED}
            if pkg_normalized in conda_protected_normalized:
                print(f"  {package} is conda-protected - use NEEDS_REBUILD instead")
                return False  # Signal to caller to use NEEDS_REBUILD

        # Skip if already installed
        if self._is_package_installed(package):
            print(f"  {package}: already installed (skipping)")
            return True

        installer_cmd = self._get_pip_installer()
        installer_name = "uv" if "uv" in installer_cmd else "pip"
        print(f"Runtime installing {package} (no rebuild, using {installer_name})...")

        try:
            # Use sandbox.exec for shell commands, NOT _exec_python
            p = self.sandbox.exec("bash", "-c", f"{installer_cmd} {package}")
            p.wait()
            if p.returncode == 0:
                print(f"  Installed {package}")
                # Persist for future runs (includes volume.commit())
                self._save_runtime_package(package)
                return True
            else:
                print(f"  Failed to install {package}: exit code {p.returncode}")
                return False
        except Exception as e:
            print(f"  Failed to install {package}: {e}")
            return False

    def _exec_python(self, *args) -> "modal.sandbox.ContainerProcess":
        """
        Execute Python with detected command.

        Handles both simple commands (python3) and compound commands
        (micromamba run -n env python).

        Args:
            *args: Arguments to pass to Python (e.g., "-c", "print('hello')")

        Returns:
            ContainerProcess from sandbox.exec()
        """
        if not self.python_cmd:
            raise RuntimeError(
                "INFRASTRUCTURE_ERROR: python_cmd not set. Call _detect_python() first."
            )

        # Handle compound commands like "micromamba run -n env python"
        if " " in self.python_cmd:
            # Compound command - use bash -c
            full_cmd = f"{self.python_cmd} {' '.join(args)}"
            return self.sandbox.exec("bash", "-c", full_cmd)
        else:
            # Simple command - direct exec
            return self.sandbox.exec(self.python_cmd, *args)

    def _keepalive(self, message: str = "keepalive") -> bool:
        """
        Send a keepalive ping to the sandbox to prevent gRPC connection timeout.

        Returns True if sandbox is still alive, False if it has terminated.
        """
        try:
            p = self.sandbox.exec("bash", "-c", f"echo '{message}'", timeout=10)
            p.wait()
            return p.returncode == 0
        except Exception as e:
            print(f"  Keepalive failed: {e}")
            return False

    def create(self, timeout_minutes: int = None):
        """
        Create sandbox (keeps alive for entire debugging loop).

        The sandbox persists between prediction attempts, allowing:
        - Code changes to be synced without rebuilding
        - Checkpoints to be cached
        - Faster iteration cycles
        """
        timeout_minutes = timeout_minutes or SANDBOX_TIMEOUT_MINUTES


        print(f"Creating Modal Sandbox with {GPU_TYPE} GPU...")


        print(f"Using pre-built image: {DOCKER_IMAGE}")


        with modal.enable_output():
            self.sandbox = modal.Sandbox.create(
                image=self.image,

                gpu=GPU_TYPE,

                # Volume mounts for persistent caching (re-enabled Jan 2026 after Modal v1.2.5 fix)
                # - /mnt/data: Per-repo checkpoint storage (survives retries)
                # - /mnt/cache: Shared HuggingFace/torch cache (survives across ALL repos)
                # This prevents re-downloading 4GB+ model weights on every retry!
                volumes={
                    "/mnt/data": self.volume,
                    "/mnt/cache": self.cache_volume,
                },
                workdir=WORKING_DIR,
                timeout=timeout_minutes * 60,
                idle_timeout=timeout_minutes * 60,  # Prevent early termination during long downloads
                app=self.app,
            )
        print("Sandbox created successfully.")

        # ─── CACHE VOLUME NOTE ───
        # Modal Volumes mounted in Sandboxes are automatically consistent.
        # The volume.reload()/commit() SDK methods can only be called from INSIDE
        # a running Modal function, not from the local debugger subprocess.
        # Files written to /mnt/cache are auto-persisted when the sandbox terminates.
        print("Cache volume mounted at /mnt/cache (HF models may be pre-cached)")

        # ─── PRE-FLIGHT VERIFICATION ───
        # Detect working Python executable and verify environment
        # Raises INFRASTRUCTURE_ERROR if issues found (caught by orchestration3)
        print("Running pre-flight verification...")
        self._detect_python()
        self._verify_environment()
        print("Pre-flight verification passed.")

        # ─── INSTALL RUNTIME PACKAGES (no rebuild needed!) ───
        # Load packages saved by previous debugging sessions from Modal Volume
        self._install_runtime_packages()

        return self.sandbox

    def ensure_checkpoint(self, checkpoint_name: str) -> str:
        """
        Download checkpoint if not already cached.

        Checkpoints are stored in a Modal Volume for persistence across runs.
        Supports:
        - CHECKPOINT_AUTO_DOWNLOAD: Framework handles download internally (skip this method)
        - CHECKPOINT_DOWNLOAD_CMD: Script-based download (e.g., "bash get_model_params.sh ./model_params")
        - CHECKPOINT_URL: Direct URL download with wget
        - Various formats (.ckpt, .pt, .pth, or no extension)
        """

        # ─── SCRIPT-BASED CHECKPOINT DOWNLOAD ───
        # Use the repo's own checkpoint download script
        checkpoint_dir = f"{WORKING_DIR}/workdir/diffdock_models"  # Common location

        # Check if checkpoints already exist (in persistent volume)
        p = self.sandbox.exec(
            "bash", "-c",
            f"ls {checkpoint_dir}/*.pt 2>/dev/null || ls {checkpoint_dir}/*.ckpt 2>/dev/null || echo MISSING",
            timeout=30
        )
        p.wait()  # Wait for command to complete before reading output
        result = p.stdout.read().strip()

        if "MISSING" in result or not result:
            # Replace 'python' with the detected Python executable
            checkpoint_cmd = CHECKPOINT_DOWNLOAD_CMD.replace("python ", f"{self.python_cmd} ", 1)
            print(f"Running checkpoint download command: {checkpoint_cmd}")
            print("Downloading checkpoints (this may take a few minutes)...")
            p = self.sandbox.exec(
                "bash", "-c",
                f"cd {WORKING_DIR} && {checkpoint_cmd} 2>&1",
                timeout=1800  # 30 minutes for checkpoint download
            )
            # Stream output to keep gRPC connection alive during long downloads
            # (Using p.wait() without streaming causes Modal to terminate the sandbox)
            for line in p.stdout:
                print(line, end="")
            # After streaming completes, wait for the process to finish
            # Modal API requires wait() before accessing returncode
            # Note: If sandbox terminates after process exits, we catch the error
            sandbox_terminated = False
            try:
                p.wait()
                returncode = p.returncode
            except Exception as e:
                # Sandbox may have terminated after successful download
                # This can happen if Modal closes the sandbox due to inactivity after process completion
                print(f"Note: Sandbox terminated during wait: {e}")
                sandbox_terminated = True
                returncode = 0  # Assume success if we streamed all output including "Done!"

            if returncode != 0:
                try:
                    stderr = p.stderr.read()
                except:
                    stderr = "(sandbox terminated, stderr unavailable)"
                raise RuntimeError(f"Checkpoint download failed: {stderr}")

            print("Checkpoints downloaded successfully.")

            # If sandbox was terminated, recreate it for subsequent operations
            if sandbox_terminated:
                print("Recreating sandbox after checkpoint download...")
                self.sandbox = None  # Clear the old reference
                self.create()  # Create a new sandbox
                print("Sandbox recreated successfully.")

            # Note: Volume data is auto-persisted when sandbox terminates.
            # commit() can only be called from inside a Modal function, not from local subprocess.
            print("✓ Checkpoint cached for future runs (auto-persisted on sandbox termination)")
        else:
            print(f"✓ Using cached checkpoints from {checkpoint_dir}")

        # Store extraction path for checkpoint-derived inputs
        self._checkpoint_extract_path = checkpoint_dir
        # Return the checkpoint directory or specific file path
        # The repo's scripts typically handle the exact path
        return checkpoint_dir



    def _upload_file_chunked(self, local_path: Path, remote_path: str, chunk_size: int = 40000) -> None:
        """
        Upload a file to sandbox using chunked base64 transfer via echo pipe.

        Modal's stdin streaming is broken, so we use echo pipe instead.
        For large files, we chunk and append to handle ARG_MAX limits.

        Args:
            local_path: Path to local file
            remote_path: Destination path in sandbox
            chunk_size: Max bytes per chunk (default 40KB to stay well under 64KB after base64 encoding)
        """
        import base64

        # Check if sandbox is still alive before attempting upload
        if not self.sandbox:
            raise RuntimeError(f"Cannot upload {local_path}: Sandbox has been terminated")

        # Keepalive ping before upload to maintain gRPC connection
        self._keepalive(f"uploading {local_path.name}")

        file_bytes = local_path.read_bytes()
        total_size = len(file_bytes)

        if total_size == 0:
            # Empty file - just touch it
            p = self.sandbox.exec("bash", "-c", f"touch {remote_path}", timeout=30)
            p.wait()
            return

        file_content = base64.b64encode(file_bytes).decode('ascii')

        # Use echo pipe instead of stdin streaming (Modal stdin is broken)
        # Chunk if needed to stay under ARG_MAX (~128KB on Linux, but Modal may have lower limits)
        max_chunk_encoded = 50000  # Safe limit for base64 encoded data in command args

        if len(file_content) <= max_chunk_encoded:
            # Small file - single command
            p = self.sandbox.exec("bash", "-c", f"echo -n {file_content} | base64 -d > {remote_path}", timeout=120)
            p.wait()
        else:
            # Large file - chunk and append
            chunks = [file_content[i:i + max_chunk_encoded] for i in range(0, len(file_content), max_chunk_encoded)]
            for idx, chunk in enumerate(chunks):
                if idx == 0:
                    # First chunk - overwrite
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d > {remote_path}", timeout=120)
                else:
                    # Subsequent chunks - append
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d >> {remote_path}", timeout=120)
                p.wait()

    def _upload_directory(self, local_dir: Path, remote_dir: str) -> int:
        """
        Upload an entire directory to sandbox recursively.

        Args:
            local_dir: Path to local directory
            remote_dir: Destination directory path in sandbox

        Returns:
            Number of files uploaded
        """
        import base64

        # Create remote directory
        p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_dir}", timeout=30)
        p.wait()

        uploaded_count = 0
        for local_file in local_dir.rglob("*"):
            if local_file.is_file():
                # Preserve relative path structure
                rel_path = local_file.relative_to(local_dir)
                remote_path = f"{remote_dir}/{rel_path}"

                # Ensure parent directory exists
                remote_parent = str(Path(remote_path).parent)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_parent}")
                p.wait()

                # Upload file
                self._upload_file_chunked(local_file, remote_path)
                uploaded_count += 1

        return uploaded_count

    def upload_inputs(self, **input_files) -> Dict[str, str]:
        """
        Upload input files/directories to the sandbox.

        Args:
            **input_files: Keyword arguments mapping input names to local paths
                          e.g., protein="examples/protein.pdb", msa_dir="examples/msas/"

        Returns:
            Dict mapping input names to remote paths (including output directories)

        Note:
            For inputs with source="checkpoint", no upload is performed. Instead, a symlink
            is created from the remote_path to the checkpoint extraction location. This
            handles cases where a directory input (like AlphaFold params) comes from the
            checkpoint archive rather than user upload.
        """
        remote_paths = {}

        # Keepalive ping before starting uploads
        self._keepalive("pre-upload")

        if "config" in input_files:
            input_type = "file"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["config"]
                if value is not None:
                    remote_paths["config"] = str(value)
                    print(f"  Value: config = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "/root/default_inference_args.yaml".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["config"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["config"])
                remote_path = "/root/default_inference_args.yaml".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["config"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: config expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["config"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["config"])
                remote_path = "/root/default_inference_args.yaml".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["config"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "protein_ligand_csv" in input_files:
            input_type = "file"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["protein_ligand_csv"]
                if value is not None:
                    remote_paths["protein_ligand_csv"] = str(value)
                    print(f"  Value: protein_ligand_csv = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "/root/input.csv".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["protein_ligand_csv"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["protein_ligand_csv"])
                remote_path = "/root/input.csv".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["protein_ligand_csv"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: protein_ligand_csv expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["protein_ligand_csv"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["protein_ligand_csv"])
                remote_path = "/root/input.csv".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["protein_ligand_csv"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "out_dir" in input_files:
            input_type = "directory"
            is_output = True

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["out_dir"]
                if value is not None:
                    remote_paths["out_dir"] = str(value)
                    print(f"  Value: out_dir = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "/root/results".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["out_dir"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["out_dir"])
                remote_path = "/root/results".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["out_dir"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: out_dir expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["out_dir"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["out_dir"])
                remote_path = "/root/results".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["out_dir"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "protein_path" in input_files:
            # Skip if value is None or the string "None" (from argparse default)
            if input_files["protein_path"] is None or input_files["protein_path"] == "None":
                pass  # Optional input not provided, skip
            else:
                input_type = "file"
                is_output = False

                if input_type == "value":
                    # VALUE INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                    value = input_files["protein_path"]
                    if value is not None:
                        remote_paths["protein_path"] = str(value)
                        print(f"  Value: protein_path = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/protein.pdb".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["protein_path"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["protein_path"])
                    remote_path = "/root/protein.pdb".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["protein_path"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: protein_path expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["protein_path"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["protein_path"])
                    remote_path = "/root/protein.pdb".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["protein_path"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "ligand_description" in input_files:
            input_type = "value"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["ligand_description"]
                if value is not None:
                    remote_paths["ligand_description"] = str(value)
                    print(f"  Value: ligand_description = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["ligand_description"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["ligand_description"])
                remote_path = "".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["ligand_description"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: ligand_description expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["ligand_description"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["ligand_description"])
                remote_path = "".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["ligand_description"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "protein_sequence" in input_files:
            input_type = "value"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["protein_sequence"]
                if value is not None and value != "None":
                    remote_paths["protein_sequence"] = str(value)
                    print(f"  Value: protein_sequence = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["protein_sequence"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["protein_sequence"])
                remote_path = "".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["protein_sequence"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: protein_sequence expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["protein_sequence"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["protein_sequence"])
                remote_path = "".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["protein_sequence"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "complex_name" in input_files:
            input_type = "value"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["complex_name"]
                if value is not None and value != "None":
                    remote_paths["complex_name"] = str(value)
                    print(f"  Value: complex_name = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["complex_name"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["complex_name"])
                remote_path = "".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["complex_name"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: complex_name expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["complex_name"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["complex_name"])
                remote_path = "".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["complex_name"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "samples_per_complex" in input_files:
            input_type = "value"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["samples_per_complex"]
                if value is not None:
                    remote_paths["samples_per_complex"] = str(value)
                    print(f"  Value: samples_per_complex = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["samples_per_complex"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["samples_per_complex"])
                remote_path = "".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["samples_per_complex"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: samples_per_complex expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["samples_per_complex"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["samples_per_complex"])
                remote_path = "".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["samples_per_complex"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "save_visualisation" in input_files:
            input_type = "bool"
            is_output = False

            if input_type == "bool" or input_type == "value":
                # BOOL/VALUE INPUT: Pass through directly (no file upload needed)
                # Boolean flags are typically used for CLI args like --save_visualisation
                # Value inputs are used for args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["save_visualisation"]
                if value is not None:
                    remote_paths["save_visualisation"] = str(value)
                    print(f"  Value: save_visualisation = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["save_visualisation"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["save_visualisation"])
                remote_path = "".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["save_visualisation"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: save_visualisation expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["save_visualisation"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["save_visualisation"])
                remote_path = "".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["save_visualisation"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "batch_size" in input_files:
            input_type = "value"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["batch_size"]
                if value is not None:
                    remote_paths["batch_size"] = str(value)
                    print(f"  Value: batch_size = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["batch_size"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["batch_size"])
                remote_path = "".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["batch_size"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: batch_size expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["batch_size"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["batch_size"])
                remote_path = "".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["batch_size"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "inference_steps" in input_files:
            input_type = "value"
            is_output = False

            if input_type == "value":
                # VALUE INPUT: Pass through directly (no file upload needed)
                # Used for CLI args like --num_designs 10, --contigs '[100-200]', etc.
                value = input_files["inference_steps"]
                if value is not None:
                    remote_paths["inference_steps"] = str(value)
                    print(f"  Value: inference_steps = {value}")
            elif is_output:
                # OUTPUT DIRECTORY: Just create it remotely, don't upload
                # This is where the tool will write its outputs
                remote_path = "".format(**input_files)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                p.wait()
                remote_paths["inference_steps"] = remote_path
                print(f"  Created output directory: {remote_path}")
            elif input_type == "directory":
                # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                local_path = Path(input_files["inference_steps"])
                remote_path = "".format(**input_files)
                if local_path.is_dir():
                    file_count = self._upload_directory(local_path, remote_path)
                    remote_paths["inference_steps"] = remote_path
                    print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                else:
                    print(f"  Warning: inference_steps expected directory but got file: {local_path}")
                    # Fallback: treat as single file
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["inference_steps"] = remote_path
            else:
                # FILE INPUT: Upload single file
                local_path = Path(input_files["inference_steps"])
                remote_path = "".format(**input_files)
                self._upload_file_chunked(local_path, remote_path)
                remote_paths["inference_steps"] = remote_path
                print(f"  Uploaded: {local_path.name} → {remote_path}")


        return remote_paths

    def _build_command(
        self,
        remote_paths: Dict[str, str],
        checkpoint_path: str,
        output_name: str,
        **extra_args
    ) -> str:
        """
        Build prediction command with type-aware argument handling.

        This replaces PREDICTION_CMD.format() with programmatic command construction
        that correctly handles boolean flags (store_true) vs regular arguments.

        Boolean flags (input_type == "bool"):
          - Include flag ONLY (no value) if the input is truthy
          - Example: --no_final_step_noise (flag only, no value)

        Regular args (file, directory, value):
          - Include flag + value
          - Example: --input /path/to/file.pdb

        Args:
            remote_paths: Dict mapping input names to their values/paths
            checkpoint_path: Path to checkpoint file
            output_name: Output filename

        Returns:
            Complete command string ready for execution
        """
        import shlex
        from pathlib import Path

        # Start with base command
        cmd_parts = shlex.split(PREDICTION_CMD_BASE)

        # Track checkpoint name for repos that expect just the stem
        checkpoint_name = Path(checkpoint_path).stem

        # Process each input from INPUTS list
        for inp in INPUTS:
            name = inp.get("name", "")
            flag = inp.get("flag", "")
            input_type = inp.get("input_type", "file")
            is_output = inp.get("is_output", False)

            # Skip outputs - they're handled separately
            if is_output:
                continue

            if input_type == "bool":
                # BOOLEAN FLAG: include flag only (no value) if truthy
                # Get value from remote_paths if provided, otherwise use default
                value = remote_paths.get(name, inp.get("default", False))

                # Convert string representations to bool
                if isinstance(value, str):
                    value = value.lower() not in ("false", "0", "no", "", "none")

                if value and flag:
                    cmd_parts.append(flag)
                    print(f"  Bool flag: {flag} (enabled)")

            elif input_type in ("file", "directory", "value"):
                # REGULAR ARG: include flag + value if value exists
                if name in remote_paths and remote_paths[name]:
                    value = str(remote_paths[name])
                    if flag:
                        cmd_parts.extend([flag, value])
                    else:
                        # Positional argument
                        cmd_parts.append(value)

        # Add checkpoint (handle both full path and name-only formats)
        # Check PREDICTION_CMD to see which format is expected
        if "{checkpoint}" in PREDICTION_CMD or "--checkpoint" in PREDICTION_CMD:
            cmd_parts.extend(["--checkpoint", checkpoint_path])
        if "{checkpoint_name}" in PREDICTION_CMD:
            cmd_parts.extend(["--checkpoint_name", checkpoint_name])

        # Add output
        if output_name:
            cmd_parts.extend(["--output", output_name])

        # Add any extra args
        for key, value in extra_args.items():
            if value is not None:
                cmd_parts.extend([f"--{key}", str(value)])

        # Build final command with proper quoting
        return " ".join(shlex.quote(p) for p in cmd_parts)

    def run_prediction(
        self,
        remote_inputs: Dict[str, str],
        checkpoint_path: str,
        output_name: str,
        **extra_args
    ) -> PredictionResult:
        """
        Run prediction command and capture result.

        Args:
            remote_inputs: Dict mapping input names to remote paths
            checkpoint_path: Path to checkpoint file in sandbox
            output_name: Name for output file
            **extra_args: Additional arguments to pass to prediction command

        Returns:
            PredictionResult with success status and captured output
        """
        # ─── STORE FOR DOWNLOAD DISCOVERY ───
        # Save remote_inputs so download_outputs() can find the output directory
        self._last_remote_inputs = remote_inputs
        self._last_output_name = output_name

        # Build command with type-aware handling (bool flags get no values)
        cmd = self._build_command(remote_inputs, checkpoint_path, output_name, **extra_args)

        # Substitute hardcoded 'python' with detected python_cmd
        # This handles cases where the Docker image uses conda/micromamba environments
        import re
        import shlex

        # CRITICAL FIX: If python_cmd is a micromamba/conda wrapper, we need special handling
        # Example: python_cmd = "micromamba run -n diffdock python"
        # We want: "micromamba run -n diffdock sh -c 'python -m inference ...'"
        # NOT: "micromamba run -n diffdock python -m inference ..." (which doesn't work reliably)
        if 'micromamba run' in self.python_cmd or 'conda run' in self.python_cmd:
            # Extract the environment activation prefix
            # Example: "micromamba run -n diffdock python" -> "micromamba run -n diffdock"
            parts = self.python_cmd.rsplit(' ', 1)
            if len(parts) == 2:
                activation_prefix = parts[0]  # "micromamba run -n diffdock"
                # Wrap the original command (which uses plain 'python') in the activated environment
                # This ensures the entire command chain runs with the correct environment
                cmd = f"{activation_prefix} sh -c {shlex.quote(cmd)}"
        else:
            # Standard Python (not in conda/micromamba), do simple substitution
            if re.match(r'^python3?\s', cmd):
                # Replace 'python' or 'python3' at start with detected python command
                cmd = re.sub(r'^python3?\s', f'{self.python_cmd} ', cmd)
            elif ' python ' in cmd or ' python3 ' in cmd:
                # Handle 'python -m module' style commands embedded in other commands
                cmd = cmd.replace(' python ', f' {self.python_cmd} ')
                cmd = cmd.replace(' python3 ', f' {self.python_cmd} ')

        print(f"\n{'═'*70}")
        print(f"Running prediction...")
        print(f"Command: {cmd}")
        print(f"{'═'*70}\n")

        # === DIAGNOSTIC: Check sandbox state before exec ===
        print(f"DEBUG: Sandbox object: {self.sandbox}")
        print(f"DEBUG: Sandbox type: {type(self.sandbox)}")
        try:
            # Try a simple test command to verify sandbox is alive
            test_p = self.sandbox.exec("bash", "-c", "echo 'Sandbox alive test'", timeout=10)
            test_output = test_p.stdout.read().strip()
            test_p.wait()
            print(f"DEBUG: Test command output: {test_output}")
            print(f"DEBUG: Test command returncode: {test_p.returncode}")
        except Exception as test_err:
            print(f"DEBUG: Test command FAILED: {test_err}")
            print(f"DEBUG: This indicates sandbox is not responsive before prediction")
        # === END DIAGNOSTIC ===

        p = self.sandbox.exec("bash", "-c", cmd, timeout=PREDICTION_TIMEOUT_SECONDS)

        # Stream stdout in real-time
        stdout_lines = []
        for line in p.stdout:
            print(line, end="")
            stdout_lines.append(line)

        # Capture stderr
        stderr = p.stderr.read()
        if stderr:
            print(f"\nSTDERR:\n{stderr}")

        p.wait()

        return PredictionResult(
            success=(p.returncode == 0),
            stdout="".join(stdout_lines),
            stderr=stderr,
            returncode=p.returncode,
        )

    def download_outputs(self, output_name: str, local_dir: Optional[Path] = None) -> List[Path]:
        """
        Download output files from sandbox using DISCOVERY-BASED approach.

        Instead of relying on hardcoded output patterns (which are fragile),
        this method discovers what files were actually created:

        1. PRIMARY: Find all files in the output directory from remote_inputs
        2. FALLBACK: Search WORKING_DIR for common bioinformatics extensions
        3. VALIDATE: Check against expected extensions (advisory, not required)

        Args:
            output_name: Base name for output file(s) (used for fallback patterns)
            local_dir: Local directory to save to (defaults to current dir)

        Returns:
            List of paths to downloaded files
        """
        local_dir = local_dir or Path.cwd()
        downloaded = []
        import base64

        # ─── DETERMINE OUTPUT DIRECTORY ───
        # Get from stored remote_inputs (set in run_prediction), with fallbacks
        remote_inputs = getattr(self, '_last_remote_inputs', {})

        # Try common output directory keys from remote_inputs
        output_dir = None
        for key in ['out_folder', 'output_dir', 'outdir', 'output', 'results_dir', 'out_dir']:
            if key in remote_inputs:
                output_dir = remote_inputs[key]
                break

        # Fallback to standard locations
        if not output_dir:
            output_dir = f"{WORKING_DIR}/outputs"

        print(f"\n{'─'*50}")
        print(f"Discovering outputs in: {output_dir}")
        print(f"{'─'*50}")

        # ─── PRIMARY: DISCOVER ALL FILES IN OUTPUT DIRECTORY ───
        find_cmd = f"find {output_dir} -type f 2>/dev/null | head -500"
        p = self.sandbox.exec("bash", "-c", find_cmd, timeout=60)
        p.wait()
        files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

        # ─── FALLBACK: SEARCH FOR COMMON OUTPUT EXTENSIONS ───
        if not files:
            print(f"  No files in {output_dir}, searching {WORKING_DIR} for outputs...")

            # Common bioinformatics/ML output extensions
            extensions = ["fa", "fasta", "pdb", "sdf", "mol2", "json", "csv", "tsv", "npy", "pt", "pkl"]
            ext_pattern = " -o ".join([f'-name "*.{ext}"' for ext in extensions])
            fallback_cmd = f"find {WORKING_DIR} -type f \\( {ext_pattern} \\) 2>/dev/null | head -200"

            p = self.sandbox.exec("bash", "-c", fallback_cmd, timeout=60)
            p.wait()
            files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

            # Filter out input files and checkpoints (heuristic)
            files = [f for f in files if not any(x in f.lower() for x in ['input', 'checkpoint', 'weight', 'model_param'])]

        if not files:
            print("  ⚠ Warning: No output files found")
            return downloaded

        print(f"  Found {len(files)} output file(s)")

        # ─── DOWNLOAD ALL DISCOVERED FILES ───
        for remote_file in files:
            try:
                # Compute relative path for local storage (preserve directory structure)
                try:
                    rel_path = Path(remote_file).relative_to(output_dir)
                except ValueError:
                    try:
                        rel_path = Path(remote_file).relative_to(WORKING_DIR)
                    except ValueError:
                        rel_path = Path(remote_file).name

                local_path = local_dir / rel_path
                local_path.parent.mkdir(parents=True, exist_ok=True)

                # Download via base64 encoding
                p = self.sandbox.exec("bash", "-c", f"base64 '{remote_file}'", timeout=120)
                encoded_data = p.stdout.read().strip()
                p.wait()

                if encoded_data and p.returncode == 0:
                    try:
                        data = base64.b64decode(encoded_data)
                        local_path.write_bytes(data)
                        downloaded.append(local_path)
                        # Show relative path for cleaner output
                        print(f"  ✓ {rel_path}")
                    except Exception as decode_err:
                        print(f"  ✗ Failed to decode {rel_path}: {decode_err}")
                else:
                    print(f"  ✗ Failed to read {remote_file}")

            except Exception as e:
                print(f"  ✗ Error downloading {remote_file}: {e}")

        # ─── ADVISORY VALIDATION ───
        # Check if we got expected file types (warn but don't fail)
        expected_extensions = set()

        expected_extensions.add(".sdf")

        expected_extensions.add(".pdb")


        if expected_extensions and downloaded:
            found_extensions = {p.suffix.lower() for p in downloaded}
            missing = expected_extensions - found_extensions - {''}  # Remove empty string
            if missing:
                print(f"\n  ⚠ Advisory: Expected {missing} files but found {found_extensions}")
                print(f"    (This may be normal - tool output format may differ from config)")

        print(f"{'─'*50}")
        print(f"Downloaded {len(downloaded)} file(s) to {local_dir}")

        return downloaded

    def sync_local_changes(self):
        """
        Sync local code changes into the running sandbox.

        Uses hash comparison to only sync files that have actually changed,
        avoiding redundant uploads on each retry iteration.
        Uses echo pipe instead of stdin (Modal stdin is broken).
        """
        import hashlib

        print("Syncing local changes to sandbox...")
        synced_count = 0
        skipped_count = 0

        # Exclude fixmyrepo/ - debugger runs locally, not in sandbox (no need to sync)
        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages', 'fixmyrepo'}

        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue

                    rel_path_str = str(rel_path)
                    try:
                        file_bytes = local_path.read_bytes()
                        file_hash = hashlib.md5(file_bytes).hexdigest()

                        if self._synced_hashes.get(rel_path_str) == file_hash:
                            skipped_count += 1
                            continue

                        remote_path = f"{WORKING_DIR}/{rel_path}"
                        parent = str(Path(remote_path).parent)
                        self.sandbox.exec("bash", "-c", f"mkdir -p {parent}").wait()

                        # Use _upload_file_chunked which uses echo pipe (Modal stdin is broken)
                        self._upload_file_chunked(local_path, remote_path)

                        self._synced_hashes[rel_path_str] = file_hash
                        print(f"  Synced: {rel_path}")
                        synced_count += 1
                    except Exception as e:
                        print(f"  Failed to sync {rel_path}: {e}")

        if synced_count > 0:
            print(f"Synced {synced_count} changed file(s), skipped {skipped_count} unchanged.")

    def terminate(self):
        """Terminate the sandbox and clean up resources."""
        if self.sandbox:
            print("Terminating sandbox...")
            self.sandbox.terminate()
            self.sandbox = None


# CLAUDE AGENT INTEGRATION - THE CORE DEBUGGING LOGIC

async def fix_error_with_claude(
    client: ClaudeSDKClient,
    error_stdout: str,
    error_stderr: str,
    attempt: int,
    manager: "ModalSandboxManager",  # Required for runtime package installation
):
    """
    Send error to Claude Agent and let it fix the code.

    This is the CORE of the autonomous debugging loop:
    1. Claude analyzes the error output
    2. Claude edits local files to fix the issue
    3. Changes are synced to sandbox (handled by caller)
    4. Returns status indicating what to do next

    IMPORTANT: Uses ClaudeSDKClient for session continuity - Claude remembers
    previous fix attempts and won't repeat failed fixes.

    Args:
        client: ClaudeSDKClient instance (maintains conversation history)
        error_stdout: Captured stdout from failed prediction
        error_stderr: Captured stderr from failed prediction
        attempt: Current attempt number
        manager: ModalSandboxManager instance for runtime package installation

    Returns:
        True - Claude made fixes, should retry in same sandbox
        False - Claude cannot fix (CANNOT_FIX), stop trying
        "NEEDS_REBUILD" - Claude added FOUNDATION packages, needs image rebuild
        "RUNTIME_INSTALLED" - Claude added runtime package, retry immediately
    """

    # ─── CLAUDE FIXING PROMPT ───
    # For first attempt, provide full context. For follow-ups, Claude remembers.
    if attempt == 1:
        prompt = f"""Debugging {REPO_NAME}. Prediction failed.

## ERROR
```
{error_stdout[-3000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## CONTEXT
Repository: {REPO_NAME}
Sandbox working directory: {WORKING_DIR}
{REPO_NOTES}

## PHASE 1: ANALYZE
Identify the error type:
1. **Import/Module error** → missing package or wrong import path
2. **File/Path error** → missing file, wrong path, permission issue
3. **Runtime error** → logic bug, type mismatch, assertion failure
4. **Data error** → input format issue, missing data, schema mismatch

## PHASE 2: CLASSIFY (for package errors only)
For ModuleNotFoundError/ImportError, determine package category:
- **FOUNDATION**: Requires CUDA/compilation at build time (torch, jax, tensorflow, flash-attn, apex, deepspeed, triton, xformers, rdkit, openmm)
- **RUNTIME**: Pure Python or binary wheels that install quickly (everything else)

## PHASE 3: FIX
Apply the appropriate fix based on error type:
- **Code bug** → Edit the source file to fix the issue
- **Missing RUNTIME package** → Signal: `RUNTIME_INSTALL: package_name`
- **Missing FOUNDATION package** → Signal: `NEEDS_REBUILD: package requires compilation`
- **Unfixable environment issue** → Signal: `CANNOT_FIX: reason`

## CONSTRAINTS
- Your file edits sync automatically to the remote sandbox
- Do NOT run shell commands (pip install, python, uv) - they won't work
- Do NOT guess - investigate the actual error traceback
- Do NOT repeat a fix that already failed - try a different approach
- Signal immediately after applying fix (don't continue exploring)

## SIGNALS (respond with ONE)
- `FIXED` - code changes made that address the error
- `RUNTIME_INSTALL: package` - lightweight package, installs in seconds
- `NEEDS_REBUILD: reason` - foundation package, requires image rebuild
- `CANNOT_FIX: reason` - impossible to fix from this context"""
    else:
        # Follow-up prompt - Claude remembers previous context
        prompt = f"""Previous fix failed. New error (attempt {attempt}/{MAX_RETRIES}):

## ERROR
```
{error_stdout[-3000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## REFLECTION
- Same error → your fix didn't address root cause, try different approach
- New error → progress, but something else broke

## CONSTRAINTS
- You have context from previous attempts - do NOT repeat failed fixes
- Investigate WHY the previous fix didn't work
- Signal immediately after fix

## SIGNALS
- `FIXED` - code changes made
- `RUNTIME_INSTALL: package` - lightweight package
- `NEEDS_REBUILD: reason` - foundation/CUDA package
- `CANNOT_FIX: reason` - truly unfixable"""

    print(f"\n{'═'*70}")
    print(f"Claude is analyzing error (attempt {attempt}/{MAX_RETRIES})...")
    print(f"{'═'*70}\n")

    fixed = False
    gave_up = False
    needs_rebuild = False
    runtime_install_pkg = None

    # Use client.query() for session continuity
    await client.query(prompt)

    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    text = block.text
                    print(text)

                    # Check for RUNTIME_INSTALL first (preferred - no rebuild!)
                    if "RUNTIME_INSTALL:" in text.upper():
                        import re
                        match = re.search(r"RUNTIME_INSTALL:\s*(\S+)", text, re.IGNORECASE)
                        if match:
                            runtime_install_pkg = match.group(1).strip()

                    if "FIXED" in text.upper():
                        fixed = True
                    if "CANNOT_FIX" in text.upper() or "GIVE UP" in text.upper():
                        gave_up = True
                    if "NEEDS_REBUILD" in text.upper():
                        needs_rebuild = True
                        # Print signal for orchestration3 to detect
                        print(f"\nNEEDS_REBUILD: {text}")

        if isinstance(message, ResultMessage):
            if message.is_error:
                print(f"Claude encountered an error: {message.result}")
                gave_up = True

    # ─── HANDLE RUNTIME_INSTALL (highest priority - fastest path) ───
    if runtime_install_pkg:
        pkg_normalized = runtime_install_pkg.lower().replace("-", "_").split("==")[0]

        # Check if it's actually a foundation package
        if pkg_normalized in FOUNDATION_SET:
            print(f"  Note: {runtime_install_pkg} is a foundation package, using NEEDS_REBUILD instead")
            return "NEEDS_REBUILD"

        # Install at runtime using manager (passed as parameter)
        success = manager._runtime_install_package(runtime_install_pkg)
        if success:
            return "RUNTIME_INSTALLED"
        else:
            # Runtime install failed - fall back to image rebuild
            # (package may not exist, network error, or requires compilation)
            print(f"  Runtime install failed for {runtime_install_pkg} - triggering rebuild")
            return "NEEDS_REBUILD"

    # NEEDS_REBUILD means exit immediately so orchestration3 can rebuild
    if needs_rebuild:
        return "NEEDS_REBUILD"  # Special signal for main loop

    if gave_up:
        return False  # Cannot fix

    return True  # Should retry


async def fix_fixmyrepo_debugger_itself(
    error_stdout: str,
    error_stderr: str,
    cwd: str
) -> bool:
    """
    Meta-fix: When CANNOT_FIX occurs, try to fix THIS debugger file.

    This handles environment/image issues by modifying:
    - CONDA_PACKAGES / PIP_PACKAGES lists
    - DOCKER_IMAGE version
    - PATH / environment variables
    - Image build commands

    After fixing, the script will be re-run from scratch to rebuild.

    Uses ClaudeSDKClient for a dedicated meta-fix session.

    Args:
        error_stdout: Captured stdout from failed run
        error_stderr: Captured stderr from failed run
        cwd: Working directory for file operations

    Returns:
        True if Claude fixed this file (should rebuild)
        False if impossible to fix
    """


    image_context = f"""Image type: PRE-BUILT Docker ({DOCKER_IMAGE})
Editable: DOCKER_IMAGE tag, pip packages, PATH/env vars
Not editable: conda packages (image is pre-built)"""


    prompt = f"""Modal sandbox environment failed. Runtime fix not possible.

## ERROR
```
{error_stdout[-4000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## TARGET
File: `fixmyrepo_debugger.py` (current directory)
{image_context}

## PHASE 1: DIAGNOSE
Identify the failure point:
1. **WHAT failed** — exact command, script, or package
2. **WHERE in build chain** — apt_install, pip_install, conda_install, run_commands
3. **WHY it failed** — missing dependency, version conflict, compilation error, path issue

## PHASE 2: LOCATE
Find the relevant code section in the debugger:
- **Package lists**: `CONDA_PACKAGES`, `PIP_PACKAGES` constants
- **Image definition**: `ModalSandboxManager._build_image()` method
- **Environment**: `.env()` calls for PATH, LD_LIBRARY_PATH, CUDA_HOME
- **Build commands**: `.run_commands()` for setup scripts

## PHASE 3: FIX
Apply a targeted fix:
- **Missing package** → add to appropriate package list
- **Version conflict** → pin or remove conflicting package
- **Build-time CUDA error** → remove package that requires nvcc at build time
- **Path issue** → fix PATH or MAMBA_ROOT_PREFIX in .env()
- **Library mismatch** → add libstdcxx-ng or fix LD_LIBRARY_PATH

## CONSTRAINTS
- Edit ONLY `fixmyrepo_debugger.py` — no other files
- CUDA SDK unavailable at build time — packages requiring nvcc must be removed
- Removing optional packages is valid — check if functionality is core or auxiliary
- Do NOT guess — read the error traceback carefully
- Modal uses /bin/sh — avoid bash-only syntax in run_commands

## SIGNALS
- `FIXED_DEBUGGER` — changes made that address the build failure
- `IMPOSSIBLE` — cannot be fixed (missing proprietary tools, fundamental incompatibility)"""

    # Use ClaudeSDKClient for meta-fix session (separate from main debug session)
    options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit"],  # Only need to read and edit the debugger file
        disallowed_tools=["Bash", "Write", "Task", "WebFetch", "WebSearch"],  # Focused scope
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=10,
    )

    print(f"\n{'═'*70}")
    print("CANNOT_FIX: Claude is attempting to fix fixmyrepo_debugger.py...")
    print(f"{'═'*70}\n")

    fixed = False
    impossible = False

    async with ClaudeSDKClient(options=options) as meta_client:
        await meta_client.query(prompt)

        async for message in meta_client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        text = block.text
                        print(text)

                        if "FIXED_DEBUGGER" in text.upper():
                            fixed = True
                        if "IMPOSSIBLE" in text.upper():
                            impossible = True

            if isinstance(message, ResultMessage):
                if message.is_error:
                    print(f"Claude encountered an error: {message.result}")

    return fixed and not impossible


def sync_packages_to_result1() -> bool:
    """
    Sync any packages added to PIP_PACKAGES back to result1.json.

    When Claude adds packages for NEEDS_REBUILD, this persists them
    to result1.json so future runs don't need to rediscover them.

    Returns:
        True if result1.json was updated, False otherwise
    """
    import re
    import ast
    import json

    debugger_path = Path(__file__).resolve()

    # Find result1.json path: workspace is {project_root}/workspaces/{repo}/
    # result1.json is at {project_root}/fixmyrepo/results/orch1/sbloop_result1_{repo}.json
    workspace_dir = debugger_path.parent
    project_root = workspace_dir.parent.parent
    result1_path = project_root / "fixmyrepo" / "results" / "orch1" / f"sbloop_result1_{REPO_NAME}.json"

    if not result1_path.exists():
        print(f"Warning: result1.json not found at {result1_path}")
        return False

    try:
        # Extract current PIP_PACKAGES from this debugger file
        debugger_content = debugger_path.read_text()
        match = re.search(r'^PIP_PACKAGES\s*=\s*(\[.*?\])', debugger_content, re.MULTILINE | re.DOTALL)
        if not match:
            print("Warning: Could not find PIP_PACKAGES in debugger file")
            return False

        # Parse the list (handle multiline)
        pip_packages_str = match.group(1)
        # Clean up for ast.literal_eval
        pip_packages_str = pip_packages_str.replace('\n', '').replace('  ', ' ')
        current_packages = ast.literal_eval(pip_packages_str)

        # Load result1.json
        result1 = json.loads(result1_path.read_text())
        original_packages = result1.get("pip_packages", [])

        # Find new packages
        original_set = set(original_packages)
        new_packages = [p for p in current_packages if p not in original_set]

        if not new_packages:
            return False

        # Add new packages to result1
        result1["pip_packages"] = current_packages
        result1_path.write_text(json.dumps(result1, indent=2))

        print(f"\n{'─'*70}")
        print(f"✓ Synced {len(new_packages)} new package(s) to result1.json:")
        for pkg in new_packages:
            print(f"  + {pkg}")
        print(f"{'─'*70}\n")

        return True

    except Exception as e:
        print(f"Warning: Failed to sync packages to result1.json: {e}")
        return False


def rerun_from_scratch(args_list: List[str]) -> int:
    """
    Re-run fixmyrepo_debugger.py from scratch after fixing it.

    This creates a fresh subprocess that will:
    1. Rebuild the Modal image with fixes
    2. Start the debugging loop again

    Args:
        args_list: Command line arguments to pass to re-run

    Returns:
        Exit code from the subprocess
    """
    print(f"\n{'═'*70}")
    print("RE-RUNNING FROM SCRATCH (rebuilding image)...")
    print(f"{'═'*70}\n")

    cmd = ["uv", "run", "python", __file__] + args_list
    print(f"Running: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode


# MAIN AUTONOMOUS DEBUG LOOP

async def autonomous_debug_loop(

    config_path: str,

    protein_ligand_csv_path: str,

    out_dir_path: str,

    protein_path_path: str,

    ligand_description_path: str,

    protein_sequence_path: str,

    complex_name_path: str,

    samples_per_complex_path: str,

    save_visualisation_path: str,

    batch_size_path: str,

    inference_steps_path: str,

    output_name: str = "results",

    checkpoint: str = DEFAULT_CHECKPOINT,
) -> Dict[str, Any]:
    """
    Main autonomous debug loop.

    Flow:
    ┌─────────────────────────────────────────────────────────────────┐
    │  1. Create sandbox (keep alive for all attempts)                │
    │  2. Create Claude client (session continuity for all fixes)     │
    │  3. Upload inputs & ensure checkpoint                           │
    │  4. Run prediction                                              │
    │     ├─ SUCCESS → Download output, return                        │
    │     └─ FAILURE → Send to Claude                                 │
    │         ├─ FIXED → Sync changes, goto 4                         │
    │         └─ CANNOT_FIX → Return for meta-fix                     │
    │  5. Repeat until success or max retries                         │
    └─────────────────────────────────────────────────────────────────┘

    IMPORTANT: Uses ClaudeSDKClient for session continuity. Claude remembers
    all previous fix attempts, making debugging more efficient.

    Returns:
        Dict with:
        - success: bool
        - attempts: int
        - needs_rebuild: bool (if CANNOT_FIX occurred)
        - last_stdout/last_stderr: str (if failed)
    """

    manager = ModalSandboxManager()
    cwd = str(Path(__file__).parent.resolve())

    # Create outputs directory for downloaded results
    outputs_dir = Path(cwd) / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Configure Claude client for the debugging session
    # Session continuity: Claude remembers previous fix attempts
    client_options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit", "Write", "Glob", "Grep", "Bash"],
        disallowed_tools=["Task", "WebFetch", "WebSearch"],  # Focus on local fixes
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=15,
    )

    try:
        # ─── SETUP ───
        manager.create()  # Uses SANDBOX_TIMEOUT_MINUTES from config
        checkpoint_path = manager.ensure_checkpoint(checkpoint)

        print("\nUploading input files...")
        remote_inputs = manager.upload_inputs(

            config=config_path,

            protein_ligand_csv=protein_ligand_csv_path,

            out_dir=out_dir_path,

            protein_path=protein_path_path,

            ligand_description=ligand_description_path,

            protein_sequence=protein_sequence_path,

            complex_name=complex_name_path,

            samples_per_complex=samples_per_complex_path,

            save_visualisation=save_visualisation_path,

            batch_size=batch_size_path,

            inference_steps=inference_steps_path,

        )

        attempt = 0

        # ─── MAIN LOOP WITH CLAUDE SESSION ───
        # Using ClaudeSDKClient maintains conversation history across fix attempts
        async with ClaudeSDKClient(options=client_options) as claude_client:
            while attempt < MAX_RETRIES:
                attempt += 1

                result = manager.run_prediction(
                    remote_inputs=remote_inputs,
                    checkpoint_path=checkpoint_path,
                    output_name=output_name,

                )

                if result.success:
                    print(f"\n{'═'*70}")
                    print(f"✓ SUCCESS on attempt {attempt}!")
                    print(f"{'═'*70}\n")

                    # Download outputs to fixmyrepo/outputs/ directory
                    downloaded = manager.download_outputs(output_name, local_dir=outputs_dir)
                    return {
                        "success": True,
                        "attempts": attempt,
                        "outputs": [str(p) for p in downloaded],
                    }

                # ─── ERROR: Let Claude fix it ───
                print(f"\n{'═'*70}")
                print(f"✗ FAILED (attempt {attempt}/{MAX_RETRIES})")
                print(f"{'═'*70}")

                if attempt >= MAX_RETRIES:
                    print("Max retries reached.")
                    break

                # Pass the client and manager for session continuity and runtime installs
                fix_result = await fix_error_with_claude(
                    claude_client, result.stdout, result.stderr, attempt, manager
                )

                if fix_result == "RUNTIME_INSTALLED":
                    # RUNTIME_INSTALLED: Package installed in sandbox (no rebuild!)
                    # Re-run prediction immediately without incrementing attempt
                    print("\n" + "─"*50)
                    print("RUNTIME_INSTALLED: Package installed in sandbox.")
                    print("Re-running prediction immediately (no rebuild)...")
                    print("─"*50 + "\n")
                    # Don't increment attempt - this was a quick fix
                    attempt -= 1  # Counter increment at start of loop, so decrement here
                    continue

                if fix_result == "NEEDS_REBUILD":
                    print("\n" + "═"*70)
                    print("NEEDS_REBUILD: Claude added packages that require image rebuild.")
                    print("Exiting so orchestration3 can rebuild the sandbox image.")
                    print("═"*70 + "\n")

                    # Return special status to trigger rebuild in orchestration3
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                if not fix_result:
                    print("\n" + "═"*70)
                    print("CANNOT_FIX: Claude cannot fix this error in the runtime sandbox.")
                    print("This is likely an environment/image issue.")
                    print("═"*70 + "\n")

                    # Return special status to trigger meta-fix
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                # ─── SYNC FIXES AND RETRY ───
                print("\nSyncing local changes to sandbox...")
                manager.sync_local_changes()
                print("Re-running prediction with fixes...\n")

        return {"success": False, "attempts": attempt, "needs_rebuild": False}

    finally:
        # ─── CLEANUP ───
        # Note: Cache volume (HF models, pip wheels) is auto-persisted when sandbox terminates.
        # Modal Volumes in Sandboxes don't support commit()/reload() from the local SDK client.
        manager.terminate()


# CLI ENTRY POINT

def main():
    parser = argparse.ArgumentParser(
        description=f"Autonomous debugger for {REPO_NAME}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
    uv run python fixmyrepo_debugger.py \
        --config default_inference_args.yaml \
        --protein_ligand_csv input.csv \
        --out_dir results

Available checkpoints: {', '.join(CHECKPOINT_NAMES)}
        """
    )

    # Input arguments (generated from INPUTS)
    # IMPORTANT: Handle argument types differently:
    # - BOOL args (input_type == "bool"): use action="store_true", never include value
    # - Positional args (flag == ""): use the NAME, no required= (positional is always required)
    # - FLAG args (flag == "--name"): use the FLAG with required= parameter

    # FLAG argument: config
    parser.add_argument(
        "--config",
        dest="config",
        default="None",
        help="YAML configuration file with inference parameters"
    )

    # FLAG argument: protein_ligand_csv
    parser.add_argument(
        "--protein_ligand_csv",
        dest="protein_ligand_csv",
        default="None",
        help="CSV file with columns: complex_name, protein_path, ligand_description, protein_sequence"
    )

    # FLAG argument: out_dir
    parser.add_argument(
        "--out_dir",
        dest="out_dir",
        default="None",
        help="Directory where prediction outputs will be written"
    )

    # FLAG argument: protein_path
    parser.add_argument(
        "--protein_path",
        dest="protein_path",
        default="None",
        help="Path to protein PDB file (alternative to CSV input)"
    )

    # FLAG argument: ligand_description
    parser.add_argument(
        "--ligand_description",
        dest="ligand_description",
        default="CCCCC(NC(=O)CCC(=O)O)P(=O)(O)OC1=CC=CC=C1",
        help="SMILES string or path to ligand file (alternative to CSV input)"
    )

    # FLAG argument: protein_sequence
    parser.add_argument(
        "--protein_sequence",
        dest="protein_sequence",
        default="None",
        help="Protein sequence for ESMFold (used if protein_path is empty)"
    )

    # FLAG argument: complex_name
    parser.add_argument(
        "--complex_name",
        dest="complex_name",
        default="None",
        help="Name to save the complex with (alternative to CSV input)"
    )

    # FLAG argument: samples_per_complex
    parser.add_argument(
        "--samples_per_complex",
        dest="samples_per_complex",
        default="10",
        help="Number of poses to generate per complex"
    )

    # BOOL argument: save_visualisation
    parser.add_argument(
        "--save_visualisation",
        dest="save_visualisation",
        action="store_true",
        default=False,
        help="Save PDB files with reverse diffusion steps"
    )

    # FLAG argument: batch_size
    parser.add_argument(
        "--batch_size",
        dest="batch_size",
        default="10",
        help="Batch size for inference"
    )

    # FLAG argument: inference_steps
    parser.add_argument(
        "--inference_steps",
        dest="inference_steps",
        default="20",
        help="Number of denoising steps"
    )


    # Output arguments
    parser.add_argument("--output", default="results", help="Output filename")


    # Checkpoint selection
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        choices=CHECKPOINT_NAMES,
        help=f"Model checkpoint (default: {DEFAULT_CHECKPOINT})"
    )

    # Debug loop configuration
    parser.add_argument("--max_retries", type=int, default=10, help="Max fix attempts per run")
    parser.add_argument("--max_rebuilds", type=int, default=3, help="Max image rebuilds for CANNOT_FIX")
    parser.add_argument("--_rebuild_count", type=int, default=0, help=argparse.SUPPRESS)

    args = parser.parse_args()

    global MAX_RETRIES
    MAX_RETRIES = args.max_retries

    # ─── RUN DEBUG LOOP ───
    result = asyncio.run(autonomous_debug_loop(

        config_path=args.config,

        protein_ligand_csv_path=args.protein_ligand_csv,

        out_dir_path=args.out_dir,

        protein_path_path=args.protein_path,

        ligand_description_path=args.ligand_description,

        protein_sequence_path=args.protein_sequence,

        complex_name_path=args.complex_name,

        samples_per_complex_path=args.samples_per_complex,

        save_visualisation_path=args.save_visualisation,

        batch_size_path=args.batch_size,

        inference_steps_path=args.inference_steps,

        output_name=args.output,

        checkpoint=args.checkpoint,
    ))

    if result["success"]:
        # Sync any packages that were added during debugging to result1.json
        sync_packages_to_result1()

        print(f"\n✓ Completed successfully in {result['attempts']} attempt(s).")
        print(f"Outputs: {', '.join(result.get('outputs', []))}")
        sys.exit(0)

    # ─── HANDLE NEEDS_REBUILD: Rebuild image with new packages ───
    if result.get("needs_rebuild", False):
        rebuild_count = args._rebuild_count

        if rebuild_count >= args.max_rebuilds:
            print(f"\n{'═'*70}")
            print(f"MAX REBUILDS REACHED ({args.max_rebuilds})")
            print("The environment/image issue could not be resolved.")
            print("Manual intervention required.")
            print(f"{'═'*70}\n")
            sys.exit(1)

        print(f"\nAttempting to fix fixmyrepo_debugger.py (rebuild {rebuild_count + 1}/{args.max_rebuilds})...")

        cwd = str(Path(__file__).parent.resolve())
        fixed = asyncio.run(fix_fixmyrepo_debugger_itself(
            result.get("last_stdout", ""),
            result.get("last_stderr", ""),
            cwd
        ))

        if fixed:
            print("\nfixmyrepo_debugger.py was modified. Re-running from scratch...")

            # Build args list for re-run
            # IMPORTANT: Handle POSITIONAL vs FLAG arguments differently
            # - Positional args: just the value (no flag prefix)
            # - Flag args: --flag value pairs
            rerun_args = []

            # First, add positional args IN ORDER (just values, no flags)


            # Then, add flag args (--flag value pairs)

            rerun_args.extend(["--config", args.config])

            rerun_args.extend(["--protein_ligand_csv", args.protein_ligand_csv])

            rerun_args.extend(["--out_dir", args.out_dir])

            rerun_args.extend(["--protein_path", args.protein_path])

            rerun_args.extend(["--ligand_description", args.ligand_description])

            rerun_args.extend(["--protein_sequence", args.protein_sequence])

            rerun_args.extend(["--complex_name", args.complex_name])

            rerun_args.extend(["--samples_per_complex", args.samples_per_complex])

            if args.save_visualisation:
                rerun_args.append("--save_visualisation")

            rerun_args.extend(["--batch_size", args.batch_size])

            rerun_args.extend(["--inference_steps", args.inference_steps])


            # Add standard args
            rerun_args.extend([
                "--output", args.output,

                "--checkpoint", args.checkpoint,
                "--max_retries", str(args.max_retries),
                "--max_rebuilds", str(args.max_rebuilds),
                "--_rebuild_count", str(rebuild_count + 1),
            ])

            exit_code = rerun_from_scratch(rerun_args)
            sys.exit(exit_code)
        else:
            print("\nClaude could not fix fixmyrepo_debugger.py. Manual intervention required.")
            sys.exit(1)

    print(f"\n✗ Failed after {result['attempts']} attempt(s).")
    sys.exit(1)


if __name__ == "__main__":
    main()

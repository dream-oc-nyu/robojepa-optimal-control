"""Run the official policy_client.py with mpc_utils.cem swapped for planners.make_planner(PLANNER).

policy_client.py calls ``mpc_utils.cem(...)`` through the module, so replacing the attribute before the script
runs is enough; the official code stays untouched. Arguments are passed through unchanged.

    REPO=<robo_jepa clone> PLANNER=cem python planners/run_client.py <policy_client.py arguments>

DETERMINISTIC=1 (default; 0 turns it off): deterministic GPU kernels, so that a seed re-run gives the same
episode (with the per-call seeding in planners.make_planner). Without it, the same camera frame can be encoded into
slightly different features from one run to the next.
"""

import os
import runpy
import sys

DETERMINISTIC = os.environ.get("DETERMINISTIC", "1") == "1"
if DETERMINISTIC:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS reads it at its first use

import torch  # noqa: E402

if DETERMINISTIC:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)  # an op without a deterministic kernel warns

# On pre-Ampere GPUs (e.g. Turing sm_75 RTX 8000), FlashAttention is unavailable and memory-efficient SDPA
# requires equal Q/KV head counts (enable_gqa=False). Expand KV heads for 1B+ GQA predictors bit-identically.
# The same holds on any GPU for fp32 inputs (PLAN_FP32=1): FlashAttention takes fp16/bf16 only, and the official
# attention() allows only Flash and memory-efficient kernels, so fp32 GQA would find no kernel at all.
if torch.cuda.is_available():
    import torch.nn.functional as _F

    _PRE_AMPERE = torch.cuda.get_device_capability()[0] < 8

    _orig_sdpa = _F.scaled_dot_product_attention
    if not getattr(_orig_sdpa, "_gqa_turing_patched", False):
        def _sdpa_turing_gqa(q, k, v, *args, enable_gqa=False, **kwargs):
            if enable_gqa and q.shape[1] != k.shape[1] and (_PRE_AMPERE or q.dtype == torch.float32):
                groups = q.shape[1] // k.shape[1]
                k = k.repeat_interleave(groups, dim=1)
                v = v.repeat_interleave(groups, dim=1)
                enable_gqa = False
            return _orig_sdpa(q, k, v, *args, enable_gqa=enable_gqa, **kwargs)

        _sdpa_turing_gqa._gqa_turing_patched = True  # type: ignore[attr-defined]
        _F.scaled_dot_product_attention = _sdpa_turing_gqa

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ["REPO"]
CLIENT_DIR = os.path.join(REPO, "scripts", "deployment", "agents", "world_model")
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "scripts", "deployment"), CLIENT_DIR]

from app.robo_jepa.mpc import mpc_utils  # noqa: E402

import planners  # noqa: E402

mpc_utils.cem = planners.make_planner(os.environ.get("PLANNER", "cem"))

# torch.hub.load("facebookresearch/vjepa2", ...) asks GitHub for the default branch on every load, before it looks at
# its cache (~/.cache/torch/hub/facebookresearch_vjepa2_main); a GitHub error then kills the episode. A repo given
# without a ref is resolved to "main" here, without the network.
import torch.hub as _hub  # noqa: E402

_parse_repo_info = _hub._parse_repo_info


def _offline_repo_info(github):
    if ":" in github:
        return _parse_repo_info(github)
    owner, name = github.split("/")
    return owner, name, "main"


_hub._parse_repo_info = _offline_repo_info

# policy_client.py loads /usr/share/fonts/dejavu/DejaVuSans.ttf (for the text on its videos), which not every node has.
# A missing font file is looked up by name among the fonts matplotlib ships (DejaVu among them).
from PIL import ImageFont  # noqa: E402

_truetype = ImageFont.truetype


def _truetype_fallback(font=None, *args, **kwargs):
    if isinstance(font, str) and not os.path.exists(font):
        import matplotlib

        local = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", os.path.basename(font))
        if os.path.exists(local):
            font = local
    return _truetype(font, *args, **kwargs)


ImageFont.truetype = _truetype_fallback

script = os.path.join(CLIENT_DIR, "policy_client.py")
sys.argv = [script] + sys.argv[1:]
os.chdir(CLIENT_DIR)
runpy.run_path(script, run_name="__main__")

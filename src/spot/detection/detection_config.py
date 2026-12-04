"""Load and validate config/detectors.yaml (no rclpy)."""

import os
from typing import Dict, List, Optional

import yaml

from spot.detection.detection_base import SHARE_DIR

ENV_VAR = "SPOT_DETECTOR_CONFIG"
_REL_PATH = os.path.join("config", "detectors.yaml")


def default_config_path() -> str:
    """$SPOT_DETECTOR_CONFIG, else <share>/spot/config/detectors.yaml."""
    return os.environ.get(ENV_VAR) or os.path.join(SHARE_DIR, _REL_PATH)


class DetectorConfigError(ValueError):
    pass


def load_config(path: Optional[str] = None) -> dict:
    """Returns {"path", "default_model", "image_topic", "backends": {name: class},
    "weights": {name: absolute path}, "options": {name: {kwarg: value}},
    "weights_param": {name: parameter}, "modes": {mode: [backend, ...]}}."""
    path = path or default_config_path()
    try:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    except OSError as e:
        raise DetectorConfigError(f"cannot read detector config {path}: {e}") from None

    def fail(msg):
        raise DetectorConfigError(f"{path}: {msg}")

    backends_raw = raw.get("backends")
    if not isinstance(backends_raw, dict) or not backends_raw:
        fail("'backends' must be a non-empty mapping")
    base_dir = os.path.dirname(os.path.abspath(path))
    backends: Dict[str, str] = {}
    weights: Dict[str, str] = {}
    options: Dict[str, dict] = {}
    weights_param: Dict[str, str] = {}
    for name, spec in backends_raw.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("class"), str) \
                or spec["class"].count(":") != 1:
            fail(f"backend {name!r} needs class: 'python.module:ClassName'")
        backends[str(name)] = spec["class"]
        w = spec.get("weights")
        if w is not None:
            if not isinstance(w, str) or not w.strip():
                fail(f"backend {name!r}: weights must be a non-empty path string")
            weights[str(name)] = resolve_path(w, base_dir)
        opts = spec.get("options", {}) or {}
        if not isinstance(opts, dict) or not all(isinstance(k, str) for k in opts):
            fail(f"backend {name!r}: options must be a mapping of keyword arguments")
        if "weights" in opts or "device" in opts:
            fail(f"backend {name!r}: set weights/device outside options")
        # an option written like a relative path (./x, ../x, ~/x, $VAR/x) is one
        options[str(name)] = {k: resolve_path(v, base_dir) if isinstance(v, str)
                              and v.startswith(("./", "../", "~", "$")) else v for k, v in opts.items()}
        wp = spec.get("weights_param")
        if wp is not None:
            if not (isinstance(wp, str) and wp.isidentifier()):
                fail(f"backend {name!r}: weights_param must be an identifier, got {wp!r}")
            if wp in weights_param.values():
                fail(f"weights_param {wp!r} used by more than one backend")
            weights_param[str(name)] = wp

    modes_raw = raw.get("modes")
    if not isinstance(modes_raw, dict) or not modes_raw:
        fail("'modes' must be a non-empty mapping")
    modes: Dict[str, List[str]] = {}
    for mode, names in modes_raw.items():
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not names:
            fail(f"mode {mode!r} must list at least one backend")
        unknown = [n for n in names if n not in backends]
        if unknown:
            fail(f"mode {mode!r} uses unknown backend(s) {unknown}; known: {sorted(backends)}")
        if len(set(names)) != len(names):
            fail(f"mode {mode!r} lists a backend twice")
        modes[str(mode)] = [str(n) for n in names]

    default_model = raw.get("default_model")
    if default_model not in modes:
        fail(f"default_model {default_model!r} is not one of the modes {sorted(modes)}")

    return {"path": path, "default_model": default_model,
            "image_topic": str(raw.get("image_topic", "/camera_insta")), "backends": backends,
            "weights": weights, "options": options,
            "weights_param": weights_param, "modes": modes}


def resolve_path(p: str, base_dir: str) -> str:
    """Expand ~ and $VARS; relative paths are relative to base_dir."""
    p = os.path.expanduser(os.path.expandvars(p.strip()))
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p)
    return os.path.normpath(p)

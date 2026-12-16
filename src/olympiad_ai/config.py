"""Configuration loading.

A *run config* (``configs/runs/*.yaml``) describes one model x data-experiment
combination end to end. It ``extends`` ``configs/base.yaml`` and overrides only
what differs, so a typical run file is ~15 lines instead of five copies of the
same 60-line YAML.

Features
--------
* ``extends: <path>``: deep-merge on top of another YAML file (relative paths
  resolve against the file that declares them; chains are allowed).
* ``${VAR:default}``: environment-variable expansion in any string, used for the
  storage root so the same configs work on Colab, a cluster or a laptop.
* ``paths:`` entries are templates filled from ``run`` fields and the
  experiment's ``N``, e.g. ``{root}/models/sft_{model_key}_{experiment}``.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def load_yaml(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``. Lists are replaced."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def expand_env(obj: Any) -> Any:
    """Expand ``${VAR}`` / ``${VAR:default}`` in every string of a nested structure."""
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    if isinstance(obj, str):

        def repl(m: re.Match) -> str:
            name, default = m.group(1), m.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise KeyError(f"Environment variable {name} is not set and has no default")

        return _ENV_RE.sub(repl, obj)
    return obj


def _absolutize_config_refs(cfg: dict, base_dir: Path) -> None:
    """Make ``paths.*_config`` references absolute relative to their declaring file."""
    paths = cfg.get("paths")
    if not isinstance(paths, dict):
        return
    for key, value in paths.items():
        if key.endswith("_config") and isinstance(value, str) and "${" not in value:
            p = Path(value)
            if not p.is_absolute():
                paths[key] = str((base_dir / p).resolve())


def load_config(path: str | os.PathLike, _seen: set | None = None) -> dict:
    """Load a YAML config, resolving ``extends`` chains and env variables."""
    path = Path(path).resolve()
    _seen = _seen or set()
    if path in _seen:
        raise ValueError(f"Circular 'extends' involving {path}")
    _seen.add(path)

    cfg = load_yaml(path)
    _absolutize_config_refs(cfg, path.parent)
    parent = cfg.pop("extends", None)
    if parent:
        parent_cfg = load_config(path.parent / parent, _seen)
        cfg = deep_merge(parent_cfg, cfg)
    return expand_env(cfg)


class RunConfig:
    """A resolved run config plus the data config it points to."""

    def __init__(self, cfg: dict, source: str | None = None):
        self.raw = cfg
        self.source = source
        run = cfg.get("run", {})
        for key in ("model_key", "experiment"):
            if key not in run:
                raise KeyError(f"run.{key} is required (in {source or 'config'})")

        data_cfg_path = cfg.get("paths", {}).get("data_config")
        self.data = load_config(data_cfg_path) if data_cfg_path else {}

        self.model_key: str = run["model_key"]
        self.experiment: str = run["experiment"]
        self.name: str = run.get("name", f"{self.model_key}_{self.experiment}")
        self.seed: int = int(run.get("seed", 42))

    @classmethod
    def from_file(cls, path: str | os.PathLike) -> RunConfig:
        return cls(load_config(path), source=str(path))

    # -- sections -----------------------------------------------------------
    def section(self, name: str) -> dict:
        return copy.deepcopy(self.raw.get(name, {}))

    @property
    def system_prompt(self) -> str:
        from .prompts import DEFAULT_SYSTEM_PROMPT

        return self.raw.get("prompting", {}).get("system_prompt", DEFAULT_SYSTEM_PROMPT)

    @property
    def model_info(self) -> dict:
        return self.data["models"][self.model_key]

    @property
    def base_model(self) -> str:
        return self.model_info["name"]

    @property
    def experiment_info(self) -> dict:
        return self.data["experiments"][self.experiment]

    # -- paths --------------------------------------------------------------
    @property
    def template_vars(self) -> dict:
        paths = self.raw.get("paths", {})
        return {
            "root": paths.get("root", "."),
            "name": self.name,
            "model_key": self.model_key,
            "experiment": self.experiment,
            "N": self.experiment_info.get("N", "") if self.data else "",
        }

    def path(self, key: str) -> str:
        """Fill the ``paths.<key>`` template, e.g. ``cfg.path("sft_model")``."""
        template = self.raw.get("paths", {}).get(key)
        if template is None:
            raise KeyError(f"paths.{key} is not defined in {self.source or 'config'}")
        return str(template).format(**self.template_vars)

    def resolve_model(self, which: str) -> str:
        """Map ``base`` / ``sft`` / ``grpo`` to a checkpoint path or HF id.

        Anything else is returned unchanged, so a literal path also works.
        """
        if which == "base":
            return self.base_model
        if which in ("sft", "grpo"):
            return self.path(f"{which}_model")
        return which

"""The one place where a fit request becomes a concrete configuration.

The v2 acceptance round found that the Web sent no ``objective_version`` (server
default v1) while the benchmark used v2, that ``isp_output`` was silently
ignored, and that the CLI defaulted differently again.  Every entry point now
calls :func:`resolve` and records the resolved mapping in its receipt.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from core import colorspace

PROFILES = ("legacy", "balanced", "adaptive")
OBJECTIVES = ("v1", "v2")
INPUT_RANGES = ("unit", "fp")
DEFAULT_SEED = 302


@dataclass(frozen=True)
class FitConfig:
    profile: str = "legacy"
    seed: int = DEFAULT_SEED
    objective_version: str = "v1"
    input_space: str | None = None
    color_matrix: str = "standard"
    source_output: str = colorspace.DEFAULT_OUTPUT
    isp_output: str = colorspace.DEFAULT_OUTPUT
    input_range: str = "unit"
    samples: str = "chart+dense"
    adam: int = 150
    lbfgs: int = 40
    polish_rounds: int = 2
    sample_tokens: tuple = field(default_factory=tuple)

    def as_dict(self) -> dict:
        return dict(profile=self.profile, seed=self.seed,
                    objective_version=self.objective_version,
                    input_space=self.input_space, color_matrix=self.color_matrix,
                    source_output=self.source_output, isp_output=self.isp_output,
                    input_range=self.input_range,
                    samples=self.samples, adam=self.adam, lbfgs=self.lbfgs,
                    polish_rounds=self.polish_rounds,
                    sample_tokens=list(self.sample_tokens))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()


def resolve(*, profile: str = "legacy", seed: int | None = None,
            objective_version: str | None = None,
            input_space: str | None = None, color_matrix: str = "standard",
            source_output: str | None = None, isp_output: str | None = None,
            input_range: str = "unit",
            samples: str = "chart+dense", sample_tokens=None,
            adam: int = 150, lbfgs: int = 40, polish_rounds: int = 2) -> FitConfig:
    """Validate and fill a request; explicit values always win over defaults."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected {PROFILES}")
    if objective_version is None:
        objective_version = "v1" if profile == "legacy" else "v2"
    if objective_version not in OBJECTIVES:
        raise ValueError(f"unknown objective_version {objective_version!r}; expected {OBJECTIVES}")
    if color_matrix not in ("standard", "off"):
        raise ValueError(f"unknown color_matrix {color_matrix!r}; expected 'standard' or 'off'")
    source_output = source_output or colorspace.DEFAULT_OUTPUT
    isp_output = isp_output or colorspace.DEFAULT_OUTPUT
    colorspace.decode_output([0.0], source_output)
    colorspace.decode_output([0.0], isp_output)
    if input_range not in INPUT_RANGES:
        raise ValueError(f"unknown input_range {input_range!r}; expected {INPUT_RANGES}")
    tokens = tuple(sample_tokens or ())
    if tokens and samples != "chart+dense":
        raise ValueError("give either sample_tokens or samples, not both")
    if profile == "adaptive" and not tokens:
        raise ValueError("profile 'adaptive' requires at least one selected sample image")
    if seed is None:
        seed = DEFAULT_SEED
    if int(seed) < 0:
        raise ValueError("seed must be non-negative")
    return FitConfig(profile=profile, seed=int(seed), objective_version=objective_version,
                     input_space=input_space, color_matrix=color_matrix,
                     source_output=source_output, isp_output=isp_output,
                     input_range=input_range,
                     samples=samples, adam=int(adam), lbfgs=int(lbfgs),
                     polish_rounds=int(polish_rounds), sample_tokens=tokens)

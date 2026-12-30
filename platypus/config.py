"""Config: typed, grouped configuration dataclasses with flat-attribute compatibility; base domains and difficulty."""
import dataclasses
import math
import torch

from platypus.config_sections import (
    DiagConfig,
    InferenceConfig,
    ModelConfig,
    OptimConfig,
    ReplayConfig,
    SECTIONS,
)

__all__ = [
    "BASE_DOMAINS",
    "Config",
    "DOMAIN_DIFFICULTY",
    "DiagConfig",
    "InferenceConfig",
    "ModelConfig",
    "OptimConfig",
    "PILE_DOMAINS",
    "ReplayConfig",
    "SECTIONS",
    "_CONFIG_DEFAULTS",
    "sample_theta",
]


class _SectionField:
    """Descriptor routing cfg.<field> to cfg.<section>.<field> while preserving Config.<field> class-level defaults."""

    __slots__ = ("section", "name", "default")

    def __init__(self, section, name, default):
        self.section = section
        self.name = name
        self.default = default

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self.default
        return getattr(obj.__dict__[self.section], self.name)

    def __set__(self, obj, value):
        setattr(obj.__dict__[self.section], self.name, value)


class _ConfigMeta(type):
    """Allows setattr(Config, field, val) without clobbering _SectionField descriptors."""

    def __setattr__(cls, name, value):
        desc = cls.__dict__.get(name)
        if isinstance(desc, _SectionField):
            desc.default = value.default if isinstance(value, _SectionField) else value
        else:
            super().__setattr__(name, value)


_SECTION_NAMES = tuple(name for name, _ in SECTIONS)
_FIELD_SECTION = {}
_CONFIG_DEFAULTS = {}
for _sec_name, _sec_cls in SECTIONS:
    _inst0 = _sec_cls()
    for _f in dataclasses.fields(_sec_cls):
        _FIELD_SECTION[_f.name] = _sec_name
        _CONFIG_DEFAULTS[_f.name] = getattr(_inst0, _f.name)
del _sec_name, _sec_cls, _inst0, _f


class Config(metaclass=_ConfigMeta):
    """Unified configuration facade composed of typed section dataclasses.

    Access options either by section (`cfg.model.d_model`, `cfg.inference.inf_distill_wake`)
    or flat (`cfg.d_model`, `cfg.inf_distill_wake`). Flat kwargs and section instances are
    both accepted by `Config(...)`.
    """

    def __init__(self, **kwargs):
        for sec_name, sec_cls in SECTIONS:
            if sec_name in kwargs and isinstance(kwargs[sec_name], sec_cls):
                self.__dict__[sec_name] = kwargs.pop(sec_name)
            else:
                self.__dict__[sec_name] = sec_cls()
        for k, v in kwargs.items():
            setattr(self, k, v)

    def to_dict(self):
        """Return a flat dictionary of all section fields plus any extra dynamic attributes."""
        out = {}
        for sec_name in _SECTION_NAMES:
            sec = self.__dict__[sec_name]
            for f in dataclasses.fields(sec):
                out[f.name] = getattr(sec, f.name)
        for k, v in self.__dict__.items():
            if k not in _SECTION_NAMES:
                out[k] = v
        return out

    def update_from_dict(self, data):
        """Update section fields (and dynamic attributes) in place from a flat dictionary."""
        for k, v in data.items():
            if k in _SECTION_NAMES:
                continue
            setattr(self, k, v)
        return self

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def __repr__(self):
        parts = ", ".join(f"{s}={self.__dict__[s]!r}" for s in _SECTION_NAMES)
        return f"Config({parts})"


for _fname, _sname in _FIELD_SECTION.items():
    type.__setattr__(Config, _fname, _SectionField(_sname, _fname, _CONFIG_DEFAULTS[_fname]))
del _fname, _sname


PILE_DOMAINS = ["Gutenberg (PG-19)", "Wikipedia (en)", "ArXiv", "PubMed Abstracts", "FreeLaw"]
BASE_DOMAINS = list(PILE_DOMAINS)
# Measured intrinsic difficulty (converged-alone BPC, from measure_difficulty.py diagnostic).
# Used to PROACTIVELY widen the shared manifold for hard domains (ArXiv hardest) before
# training them - giving hard content room from the start, rather than a reactive trigger.
DOMAIN_DIFFICULTY = {
    "Gutenberg (PG-19)": 2.398,
    "Wikipedia (en)": 2.629,
    "ArXiv": 2.661,
    "PubMed Abstracts": 2.137,
    "FreeLaw": 2.149,
}


def sample_theta(n, device=None):
    """Random base impedance per neuron. Every distribution uses the SAME n uniform draws, so the
    global RNG stream (and hence data order) is identical across distributions."""
    lo, hi, dist = Config.theta_low, Config.theta_high, Config.theta_dist
    u = torch.rand(n, device=device)
    if dist == "uniform":
        return u * (hi - lo) + lo
    if dist == "constant":
        return torch.full_like(u, (lo + hi) / 2)
    if dist == "lognormal":  # median (lo+hi)/2, heavy right tail: a few very hard-to-write units
        z = torch.erfinv(2 * u.clamp(1e-6, 1 - 1e-6) - 1) * math.sqrt(2)
        return (lo + hi) / 2 * torch.exp(Config.theta_sigma * z)
    if dist == "bimodal":  # most units easy (lo..mid); a reserve fraction hard (hi..hi+1)
        f = Config.theta_reserve
        return torch.where(u < 1 - f, lo + (u / (1 - f)) * ((lo + hi) / 2 - lo), hi + (u - (1 - f)) / f)
    raise ValueError(dist)

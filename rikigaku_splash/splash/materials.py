from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class FluidMaterialSpec:
    key: str
    label: str
    density: float
    consistency_k: float
    flow_index_n: float
    yield_stress: float
    tension: float
    marangoni_beta: float
    pinch_strength: float
    relax_time_s: float
    elastic_mod: float
    gas_content: float
    evap_rate: float
    refractive_index: float
    tint_rgb: tuple[float, float, float] | None
    opacity: float
    glossiness: float

MATERIAL_DB: dict[str, FluidMaterialSpec] = {
    "water": FluidMaterialSpec("water", "水", 998.2, 0.0010, 1.00, 0.04, 0.0728, 0.002, 1.05, 0.001, 0.0, 0.0, 1.5e-6, 1.333, None, 0.0, 1.0),
    "lotion": FluidMaterialSpec("lotion", "ローション", 1040.0, 0.92, 0.58, 1.35, 0.046, 0.018, 0.42, 0.85, 16.0, 0.0, 2.0e-7, 1.415, (0.96, 0.98, 1.0), 0.14, 1.35),
    "soda": FluidMaterialSpec("soda", "炭酸水", 1005.0, 0.0012, 0.98, 0.02, 0.062, 0.028, 1.25, 0.002, 0.0, 1.0, 4.5e-6, 1.335, (0.95, 0.99, 1.0), 0.18, 1.15),
    "paint_pink": FluidMaterialSpec("paint_pink", "ペンキ", 1250.0, 1.45, 0.74, 4.50, 0.038, 0.005, 0.25, 0.15, 6.0, 0.0, 8.0e-7, 1.460, (0.98, 0.28, 0.62), 0.96, 0.95),
    "slime": FluidMaterialSpec("slime", "スライム", 1080.0, 2.20, 0.52, 3.20, 0.042, 0.022, 0.15, 1.60, 28.0, 0.0, 1.0e-7, 1.430, (0.20, 0.92, 0.65), 0.48, 1.30),
}

MATERIAL_ORDER: tuple[str, ...] = ("water", "lotion", "soda", "paint_pink", "slime")

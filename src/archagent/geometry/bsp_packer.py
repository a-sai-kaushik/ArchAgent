"""Floor plan packer facade delegating to the Staggered Spine-BSP Solver."""

from __future__ import annotations

from archagent.geometry.spine_solver import compass_north_angle_deg, solve_floor_plan
from archagent.schemas import (
    ArchitecturalBrief,
    BuildableBounds,
    FloorPlanLayout,
    Setbacks,
    ZoningPlan,
)
from archagent.standards import (
    EXTERIOR_WALL_THICKNESS_FT,
    INTERIOR_WALL_THICKNESS_FT,
)


def pack_floor_plan(
    brief: ArchitecturalBrief,
    setbacks: Setbacks,
    buildable: BuildableBounds,
    zoning: ZoningPlan | None = None,
    ceiling_height_ft: float = 10.0,
    ext_thickness_ft: float = EXTERIOR_WALL_THICKNESS_FT,
    int_thickness_ft: float = INTERIOR_WALL_THICKNESS_FT,
    cap_human_scale: bool = True,
) -> FloorPlanLayout:
    """Solve a non-grid, single-entry residential layout via Staggered Spine-BSP."""
    return solve_floor_plan(
        brief=brief,
        setbacks=setbacks,
        buildable=buildable,
        zoning=zoning,
        ceiling_height_ft=ceiling_height_ft,
        ext_thickness_ft=ext_thickness_ft,
        int_thickness_ft=int_thickness_ft,
        cap_human_scale=cap_human_scale,
    )


__all__ = ["compass_north_angle_deg", "pack_floor_plan"]

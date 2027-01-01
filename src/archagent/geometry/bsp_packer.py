"""Floor plan packer facade dispatching between OR-Tools CP-SAT and Staggered Spine-BSP."""

from __future__ import annotations

from archagent.geometry.spine_solver import compass_north_angle_deg, solve_floor_plan
from archagent.geometry.validator import validate_layout
from archagent.logging_utils import get_logger
from archagent.schemas import (
    ArchitecturalBrief,
    BuildableBounds,
    FloorPlanLayout,
    Setbacks,
    SolverEngine,
    ZoningPlan,
)
from archagent.standards import (
    EXTERIOR_WALL_THICKNESS_FT,
    INTERIOR_WALL_THICKNESS_FT,
)

logger = get_logger(__name__)


def pack_floor_plan(
    brief: ArchitecturalBrief,
    setbacks: Setbacks,
    buildable: BuildableBounds,
    zoning: ZoningPlan | None = None,
    ceiling_height_ft: float = 10.0,
    ext_thickness_ft: float = EXTERIOR_WALL_THICKNESS_FT,
    int_thickness_ft: float = INTERIOR_WALL_THICKNESS_FT,
    cap_human_scale: bool = True,
    solver_engine: SolverEngine = "auto",
) -> FloorPlanLayout:
    """Solve a single- or multi-floor residential layout via OR-Tools CP-SAT or Spine-BSP fallback."""
    if brief.floors > 1:
        from archagent.geometry.multifloor import solve_multifloor_plan

        return solve_multifloor_plan(
            brief=brief,
            setbacks=setbacks,
            buildable=buildable,
            zoning=zoning,
            ceiling_height_ft=ceiling_height_ft,
            ext_thickness_ft=ext_thickness_ft,
            int_thickness_ft=int_thickness_ft,
            cap_human_scale=cap_human_scale,
            solver_engine=solver_engine,
        )

    if solver_engine in {"auto", "ortools"}:
        from archagent.geometry.cpsat_solver import solve_floor_plan_cpsat

        candidate = solve_floor_plan_cpsat(
            brief=brief,
            setbacks=setbacks,
            buildable=buildable,
            zoning=zoning,
            ceiling_height_ft=ceiling_height_ft,
            ext_thickness_ft=ext_thickness_ft,
            int_thickness_ft=int_thickness_ft,
            cap_human_scale=cap_human_scale,
        )
        # If human-scale capped envelope was shrunk too tightly (e.g. from small LLM area guesses),
        # retry CP-SAT on the full buildable envelope before falling back to Spine-BSP!
        if candidate is None and cap_human_scale:
            logger.info("CP-SAT infeasible under capped envelope — retrying with full buildable envelope.")
            candidate = solve_floor_plan_cpsat(
                brief=brief,
                setbacks=setbacks,
                buildable=buildable,
                zoning=zoning,
                ceiling_height_ft=ceiling_height_ft,
                ext_thickness_ft=ext_thickness_ft,
                int_thickness_ft=int_thickness_ft,
                cap_human_scale=False,
            )
        if candidate is not None:
            if solver_engine == "ortools":
                return candidate
            check = validate_layout(candidate, adjacencies=brief.adjacencies, brief=brief)
            dead_gap = abs(sum(r.area_sqft for r in candidate.rooms) - candidate.active_envelope.area_sqft)
            if check.passed and dead_gap < 2.0:
                return candidate
            logger.info(
                "CP-SAT layout rejected in auto mode (errors=%d, dead_gap=%.1f sq.ft) — falling back to Staggered Spine-BSP.",
                check.hard_errors,
                dead_gap,
            )
        else:
            logger.info("CP-SAT solver unavailable/infeasible — falling back to Staggered Spine-BSP.")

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

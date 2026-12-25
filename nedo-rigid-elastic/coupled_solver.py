"""Two-way coupled Rigid-Body + NeDO Volumetric Elastic-Body Solver."""
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np
import torch

from paths import NEDO_ROOT as NEDO_GITHUB_DIR
if str(NEDO_GITHUB_DIR) not in sys.path:
    sys.path.insert(0, str(NEDO_GITHUB_DIR))

from nedo.collision.topology import morton_mesh_permutation
from nedo.config import PhysicsConfig, SolverConfig, TetMaterial, inference_weights, load_checkpoint
from nedo.model import TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

from rigid_body import RigidBodySystem, RigidBodyTarget


def compute_min_tet_jacobian(positions: torch.Tensor, tets: torch.Tensor, dm_inverse: torch.Tensor) -> float:
    """Compute minimum deformation gradient determinant det(F) across all tetrahedra."""
    corners = positions[tets]
    ds = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
    f = ds @ dm_inverse
    dets = torch.linalg.det(f)
    return float(dets.min().item())


class RigidElasticSolver:
    """Couples NeDO's pretrained neural volumetric elastic solver with dynamic rigid bodies."""

    def __init__(
        self,
        rest_vertices: torch.Tensor,
        tets: torch.Tensor,
        rigid_system: RigidBodySystem,
        *,
        tet_material: TetMaterial,
        physics_config: PhysicsConfig,
        solver_config: SolverConfig,
        checkpoint_path: Path = NEDO_GITHUB_DIR / "checkpoints" / "2026-12-05.pt",
        reaction_ema: float = 0.5,
    ):
        self.device = rest_vertices.device
        self.rigid_system = rigid_system
        self.physics_config = physics_config
        self.solver_config = solver_config
        self.tet_material = tet_material
        self.reaction_ema = reaction_ema

        # Morton-order elastic mesh for GPU cache locality
        perm, inv_perm, elem_order = morton_mesh_permutation(rest_vertices, tets)
        self.perm = perm
        self.inv_perm = inv_perm
        rest_ord = rest_vertices[perm].contiguous()
        tets_ord = inv_perm[tets][elem_order].contiguous()

        self.model = TetModelBuilder(rest_ord, tets_ord).build(
            tet_material, physics_config, filter_rings=solver_config.filter_rings
        )
        self.orig_surface_faces = perm[self.model.faces].contiguous()

        weights = inference_weights(load_checkpoint(checkpoint_path))
        self.network = LearnedOptimizer(**weights["config"]["network"]).to(self.device).eval()
        self.network.load_state_dict(weights["network"])

        self.solver = Solver(
            self.model,
            self.network,
            rigid_system.faces,
            config=solver_config,
        )
        if self.solver.body_query is None:
            raise RuntimeError("RigidBodySystem must contain at least one rigid body mesh")
        self.rigid_system.build_component_map(self.solver.body_query)

        self.state = State(rest_ord.clone(), torch.zeros_like(rest_ord))
        self.last_forces = torch.zeros((len(rigid_system.bodies), 3), dtype=torch.float32, device=self.device)
        self.last_torques = torch.zeros((len(rigid_system.bodies), 3), dtype=torch.float32, device=self.device)
        self.last_reactions = None
        self.body_positions = rigid_system.world_vertices()

    @torch.no_grad()
    def step(
        self,
        t: float,
        target_fn: Callable[[float], dict[str, RigidBodyTarget]] | None = None,
        *,
        compute_diagnostics: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        dt = self.physics_config.dt
        body_current = self.body_positions
        targets = None if target_fn is None else target_fn(t + dt)

        # 1. Advance dynamic/PD-actuated rigid bodies using reaction forces from elastic body
        self.rigid_system.step(
            dt,
            self.physics_config.gravity,
            targets,
            self.last_forces,
            self.last_torques,
        )
        body_next = self.rigid_system.world_vertices()

        # 2. Solve volumetric elastic body with NeDO pretrained neural optimizer + DAT
        x_prev = self.state.positions.clone()
        control = Control(body_current=body_current, body_next=body_next)
        terms = self.solver.step(self.state, control, compute_energy=compute_diagnostics)
        self.body_positions = body_next

        # 3. Compute exact Newton's 3rd law contact reactions on each rigid body
        body_contact = self.solver.body_query.query(x_prev, body_next, body_current)
        reactions = self.rigid_system.compute_contact_reactions(
            self.state.positions,
            x_prev,
            body_contact,
            self.physics_config,
            self.tet_material.friction,
        )
        alpha = self.reaction_ema
        self.last_forces = alpha * reactions["forces"] + (1.0 - alpha) * self.last_forces
        self.last_torques = alpha * reactions["torques"] + (1.0 - alpha) * self.last_torques
        self.last_reactions = reactions

        step_ms = (time.perf_counter() - t0) * 1000.0
        info = {"step_ms": step_ms}
        if compute_diagnostics:
            min_det = compute_min_tet_jacobian(self.state.positions, self.model.tets, self.model.tet_dm_inverse)
            contact = self.solver.body_query.query(self.state.positions, body_next)
            gap = ((self.state.positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
            max_pen_mm = float((-gap).clamp_min(0.0).max().item() * 1000.0)
            com = (self.state.positions * self.model.vertex_mass[:, None]).sum(0) / self.model.vertex_mass.sum()
            info.update({
                "min_det_F": min_det,
                "max_pen_mm": max_pen_mm,
                "bunny_com": com.cpu().tolist(),
                "bunny_y_min": float(self.state.positions[:, 1].min().item()),
                "normal_forces": reactions["normal_force_mag"].cpu().tolist(),
                "reaction_forces": reactions["forces"].cpu().tolist(),
                "friction_forces": reactions["friction_force"].cpu().tolist(),
                "active_contacts": reactions["active_contacts"].cpu().tolist(),
                "body_centers": [b.position.cpu().tolist() for b in self.rigid_system.bodies],
                "energy": terms,
            })
        return info

    def ordered_elastic_positions(self) -> torch.Tensor:
        return self.state.positions[self.inv_perm]

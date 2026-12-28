from dataclasses import replace
import math

import torch

from ..collision.joint import BodyDAT
from ..energy import cross_contact, scalar_terms
from ..state import Control, History


class JointBody:
    """Coupled cloth-and-body stepper using joint DAT to keep fast-moving colliders intersection-free."""

    def __init__(self, solver, body, body_faces, config, targets=None):
        self.solver = solver
        self.config = config
        self.positions = body.clone()
        self.targets = targets
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config)
        num_verts = len(solver.model.rest)
        self.body_contact = solver.body_query.allocate_planes(num_verts, body.device)
        num_components = len(solver.body_query.components)
        if num_components == 1:
            prev_face_shape = (num_verts,)
        else:
            prev_face_shape = (num_verts, num_components)
        self.prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=body.device)
        self.body_max_dist = max(0.01, 4.0 * solver.model.config.body_contact_radius)
        self._frame_origin = (
            body[self.joint.comoving_anchor_indices].mean(dim=0)
            if (config.comoving_frame and len(self.joint.comoving_anchor_indices) > 0)
            else None
        )
        self.metrics = {}

    def _contact(self, state, frame_body, *, refit=True):
        self.solver.body_query.query_into(
            state.candidate,
            self.positions,
            frame_body,
            self.body_contact,
            max_dist=self.body_max_dist,
            cull_radius=self.body_max_dist,
            prev_faces=self.prev_faces,
            refit=refit,
        )
        state.body_contact = self.body_contact
        if self.targets is not None and (refit or self.solver.energy.targets is None):
            self.solver.energy.targets = self.targets(self.positions)

    def _pressure(self, cloth, previous, *, gradient, current=None, out=None):
        config = self.config
        return cross_contact(
            self.joint,
            cloth,
            self.positions,
            config.pair_contact_stiffness,
            gradient=gradient,
            previous=previous,
            radius=config.pair_contact_radius,
            friction=self.solver.model.material.friction,
            current=current,
            out=out,
        )

    @torch.no_grad()
    def step(self, state, control, *, compute_energy=True):
        max_step = self.config.max_local_body_step
        if max_step > 0.0 and self.config.max_substeps > 1:
            b0 = control.body_current
            b1 = control.body_next
            dt = float(self.solver.model.config.dt)
            if self._frame_origin is not None:
                idx = self.joint.comoving_anchor_indices
                c0 = b0[idx].mean(dim=0)
                c1 = b1[idx].mean(dim=0)
                diff = (b1 - c1) - (b0 - c0)
                c_vel = (c1 - c0) / max(dt, 1.0e-9)
                rel_cloth_disp = float(((state.velocity - c_vel) * dt).norm(dim=-1).max().item()) if len(state.velocity) else 0.0
            else:
                diff = b1 - b0
                rel_cloth_disp = float((state.velocity * dt).norm(dim=-1).max().item()) if len(state.velocity) else 0.0
            if self.joint.has_unused_vertices:
                diff = diff[self.joint.body_surface]
            local_disp = float(diff.norm(dim=-1).max().item()) if len(diff) else 0.0
            # Trigger CFL substeps for BOTH fast local body motion AND violent relative braking impulses
            # (e.g. -20g stop where body pose barely changes in comoving frame but cloth inertia surges).
            eff_disp = max(local_disp, 0.8 * rel_cloth_disp)
            n_sub = min(int(math.ceil(eff_disp / max_step)), int(self.config.max_substeps))
            if n_sub > 1:
                return self._step_subdivided(state, control, n_sub, compute_energy=compute_energy)
        return self._step_single(state, control, compute_energy=compute_energy)

    @torch.no_grad()
    def _step_subdivided(self, state, control, n_sub: int, *, compute_energy: bool):
        solver = self.solver
        orig_cfg = solver.model.config
        orig_jmodel = self.joint.model
        sub_cfg = replace(orig_cfg, dt=orig_cfg.dt / n_sub)
        start_frame = state.frame
        b0 = control.body_current
        b1 = control.body_next
        out = {}
        try:
            solver.model.config = sub_cfg
            self.joint.model = replace(orig_jmodel, config=sub_cfg)
            prev_b = b0
            for s in range(1, n_sub + 1):
                frac = s / n_sub
                next_b = b1 if s == n_sub else torch.lerp(b0, b1, frac)
                sub_ctrl = Control(prev_b, next_b, control.pin_targets, control.attachment_targets)
                out = self._step_single(state, sub_ctrl, compute_energy=compute_energy and s == n_sub)
                prev_b = next_b
        finally:
            solver.model.config = orig_cfg
            self.joint.model = orig_jmodel
            state.frame = start_frame + 1
        return out

    @torch.no_grad()
    def _step_single(self, state, control, *, compute_energy=True):
        solver = self.solver
        use_comoving = self._frame_origin is not None
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        world_inertial, world_init = solver.predict(state, control)

        if use_comoving:
            c_prev = self._frame_origin
            c_next = control.body_next[self.joint.comoving_anchor_indices].mean(dim=0)
            world_x_prev = state.positions
            local_x_prev = world_x_prev - c_prev
            frame_body = self.positions - c_prev
            target = control.body_next - c_next
            state.positions = local_x_prev
            state.inertial = world_inertial - c_next
            init_target = world_init - c_next
            self.positions = frame_body.clone()
        else:
            frame_body = self.positions.clone()
            target = control.body_next
            state.inertial = world_inertial
            init_target = world_init

        detections = self.joint.detections
        if self.config.pair_contact_stiffness:
            previous = torch.cat((state.positions, frame_body))
        else:
            previous = None

        # Bounded multi-refresh initial projection (mirrors Solver.prepare) so large inertial steps
        # are not prematurely truncated at the single broad-phase safe ball radius.
        cand = state.positions
        b_cur = frame_body
        for _ in range(8):
            cand, b_cur = self.joint.project(cand, b_cur, init_target, b_cur)
            if not self.joint.last_refreshed:
                break
        state.candidate, self.positions = cand, b_cur
        state.collision_snapshot = self.joint.cloth_snapshot
        state.iteration = 0
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])

        network = solver.inference_network()
        body_dirty = True
        for _ in range(solver.config.iterations):
            self._contact(state, frame_body, refit=body_dirty)
            inputs = solver.network_inputs(state, state.candidate)
            candidate = state.candidate
            combined = None
            if self.config.pair_contact_stiffness:
                combined = self.joint.pack(candidate, self.positions)
                self._pressure(candidate, previous, gradient=True, current=combined, out=inputs["gradient"][0])
            update, history = network(**inputs)
            cloth_prop = candidate + update[0]
            if solver.has_pins and control.pin_targets is not None:
                cloth_prop = cloth_prop.clone()
                cloth_prop[solver.pin_indices] = (
                    control.pin_targets - c_next if use_comoving else control.pin_targets
                )
            state.candidate, self.positions = self.joint.project(
                candidate, self.positions, cloth_prop, target, current=combined,
            )
            body_dirty = self.joint.last_body_moved
            state.collision_snapshot = self.joint.cloth_snapshot
            state.history = History(history.last_gradient, (state.candidate - candidate)[None], history.log_scale)
            state.iteration += 1

        self.metrics = {}
        terms = {}
        if compute_energy:
            self._contact(state, frame_body, refit=body_dirty)
            error = (self.positions - target).norm(dim=-1)
            self.metrics = {
                "iterations": state.iteration,
                "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
                "body_target_max_mm": float(error.max() * 1000),
                "joint_detections": self.joint.detections - detections,
            }
            _, terms = solver.energy.evaluate(
                state.candidate, state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
            )
            if self.config.pair_contact_stiffness:
                terms["pair_contact"] = self._pressure(state.candidate, previous, gradient=False)

        if use_comoving:
            world_x_next = state.candidate + c_next
            world_vel = (world_x_next - world_x_prev) / solver.model.config.dt
            state.positions = world_x_prev
            state.candidate = world_x_next
            self.positions = self.positions + c_next
            self._frame_origin = c_next
            solver.finish(state, velocity=world_vel)
        else:
            solver.finish(state)
        return scalar_terms(terms) if compute_energy else {}

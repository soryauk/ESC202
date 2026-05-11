# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity command generator for an upright biped (AnymalD pitched 90° back)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class BipedBalanceVelocityCommand(UniformVelocityCommand):
    """Velocity command for an upright biped (AnymalD reared up ~90° on hind feet).

    Stores the velocity command in the robot's body frame using the axes that are
    meaningful when the robot is upright:

        command[:, 0] = lin_vel_z   (along body Z = horizontal forward/back when upright)
        command[:, 1] = lin_vel_y   (along body Y = sideways)
        command[:, 2] = ang_vel_x   (around body X = vertical / yaw when upright)

    Heading is defined as the world-frame angle of body Z projected to the XY plane.
    This is numerically stable when the robot is upright (body X is vertical), unlike
    the default ``robot.data.heading_w`` which projects body X.
    """

    cfg: BipedBalanceVelocityCommandCfg

    def __init__(self, cfg: BipedBalanceVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # cache a body-Z unit vector (shape (1, 3)) for heading computation
        self._body_z_unit = torch.tensor([[0.0, 0.0, 1.0]], device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        r = torch.empty(len(env_ids), device=self.device)
        # body-Z velocity (forward/back when upright)
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_z)
        # body-Y velocity (sideways)
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        # body-X angular velocity (yaw around world Z when upright)
        self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_x)
        if self.cfg.heading_command:
            self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    def _update_command(self):
        if self.cfg.heading_command:
            env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            if len(env_ids) > 0:
                heading_w = self._biped_heading_w(env_ids)
                heading_error = math_utils.wrap_to_pi(self.heading_target[env_ids] - heading_w)
                self.vel_command_b[env_ids, 2] = torch.clip(
                    self.cfg.heading_control_stiffness * heading_error,
                    min=self.cfg.ranges.ang_vel_x[0],
                    max=self.cfg.ranges.ang_vel_x[1],
                )
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[standing_env_ids, :] = 0.0

    def _update_metrics(self):
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        # error in body Z and Y linear velocity tracking
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, [2, 1]], dim=-1)
            / max_command_step
        )
        # error in body X angular velocity tracking
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 0]) / max_command_step
        )

    def _biped_heading_w(self, env_ids: torch.Tensor) -> torch.Tensor:
        # body Z direction in world frame, projected to XY plane
        n = self.robot.data.root_quat_w[env_ids].shape[0]
        body_z_w = math_utils.quat_apply(
            self.robot.data.root_quat_w[env_ids], self._body_z_unit.expand(n, 3)
        )
        return torch.atan2(body_z_w[:, 1], body_z_w[:, 0])

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # goal velocity from command (body Z, body Y components)
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_zy_velocity_to_arrow(self.command[:, :2])
        # current velocity from actual body Z, Y velocity
        vel_arrow_scale, vel_arrow_quat = self._resolve_zy_velocity_to_arrow(
            self.robot.data.root_lin_vel_b[:, [2, 1]]
        )
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def _resolve_zy_velocity_to_arrow(
        self, zy_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert (body Z, body Y) velocity to an arrow rotation in world frame.

        The X-axis arrow marker is rotated so it points along the world-frame projection
        of the desired motion in the horizontal plane. This stays correct regardless of
        the robot's pitch (works for both quadruped and upright biped stance).
        """
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(zy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(zy_velocity, dim=1) * 3.0
        # construct velocity vector in body frame: (0, vy, vz)
        v_body = torch.zeros(zy_velocity.shape[0], 3, device=self.device)
        v_body[:, 1] = zy_velocity[:, 1]
        v_body[:, 2] = zy_velocity[:, 0]
        # rotate into world frame
        v_world = math_utils.quat_apply(self.robot.data.root_quat_w, v_body)
        # heading angle in world XY plane
        heading_angle = torch.atan2(v_world[:, 1], v_world[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        return arrow_scale, arrow_quat


@configclass
class BipedBalanceVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`BipedBalanceVelocityCommand`."""

    class_type: type = BipedBalanceVelocityCommand

    @configclass
    class Ranges:
        """Uniform distribution ranges for the biped velocity commands."""

        lin_vel_z: tuple[float, float] = MISSING
        """Range for the body-Z linear velocity command (forward/back when upright). m/s."""

        lin_vel_y: tuple[float, float] = MISSING
        """Range for the body-Y linear velocity command (sideways). m/s."""

        ang_vel_x: tuple[float, float] = MISSING
        """Range for the body-X angular velocity command (yaw when upright). rad/s."""

        heading: tuple[float, float] | None = None
        """Range for the heading command (target angle of body Z projected to world XY). rad."""

    ranges: Ranges = MISSING

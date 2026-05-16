# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.commands import (
    BipedBalanceDemoCommandCfg,
)

from .flat_biped_balance_env_cfg import AnymalDFlatBipedBalanceEnvCfg


@configclass
class AnymalDFlatBipedBalanceDemoEnvCfg(AnymalDFlatBipedBalanceEnvCfg):
    """Demo env: a single robot follows a scripted circle-then-square trajectory."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # single robot for clean demo recordings
        self.scene.num_envs = 1
        self.scene.env_spacing = 4.0

        # tighter framing that tracks the robot through the trajectory
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.eye = (3.5, 3.5, 2.0)
        self.viewer.lookat = (0.0, 0.0, 0.5)

        # disable observation noise and external pushes so motion is deterministic
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # extend episode so the schedule fits (circle 8s + 4 * (3s + 1.5s) ≈ 26s)
        self.episode_length_s = 30.0

        # scripted command — disable heading PD so it does not fight the schedule;
        # huge resampling window so the parent never re-randomises mid-demo
        self.commands.base_velocity = BipedBalanceDemoCommandCfg(
            asset_name="robot",
            resampling_time_range=(1e6, 1e6),
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            heading_command=False,
            debug_vis=True,
            ranges=BipedBalanceDemoCommandCfg.Ranges(
                lin_vel_z=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_x=(0.0, 0.0),
                heading=(-math.pi, math.pi),
            ),
        )

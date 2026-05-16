# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.envs.mdp import is_alive
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.commands import (
    BipedBalanceVelocityCommandCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards import (
    #feet_biped_balance_air_time,
    balance_trick_penalty,
    front_feet_contact_penalty,
    front_feet_height_reward,
    limb_contact_penalty,
    balance_trick_tilt_reward,
    balance_trick_flat_penalty,
    rear_feet_hop,
    track_biped_lin_vel_exp,
    track_biped_ang_vel_exp,
)
from isaaclab.managers import RewardTermCfg as RewTerm

from .rough_env_cfg import AnymalDRoughEnvCfg


@configclass
class AnymalDFlatBipedBalanceEnvCfg(AnymalDRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # higher-resolution viewport for recorded videos
        self.viewer.resolution = (2560, 1440)

        # override rewards
        self.rewards.lin_vel_z_l2.weight = 0.0
        self.rewards.ang_vel_xy_l2.weight = 0.0
        self.rewards.dof_torques_l2.weight = 0.0
        self.rewards.dof_acc_l2.weight = 0.0
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.dof_pos_limits.weight = 0.0
        self.rewards.track_lin_vel_xy_exp.weight = 0.0
        self.rewards.track_ang_vel_z_exp.weight = 0.0
        
        # self.rewards.balance_trick_penalty = RewTerm(
        #     func=balance_trick_penalty,
        #     weight=-4.0,
        #     params={
        #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"),
        #     },
        # )

        self.rewards.limb_contact_penalty = RewTerm(
            func=limb_contact_penalty,
            weight=-2.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"),
                "knee_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*SHANK"),
                "shoulder_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*HIP"),
            },
        )

        self.rewards.front_feet_contact_penalty = RewTerm(
            func=front_feet_contact_penalty,
            weight=-2.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"),
            },
        )

        self.rewards.front_feet_height = RewTerm(
            func=front_feet_height_reward,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*F_HIP"),
                "threshold": 1.5,
            },
        )

        # self.rewards.balance_trick_tilt_reward = RewTerm(
        #     func=balance_trick_tilt_reward,
        #     weight=1.0,
        #     params={
        #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"),
        #         "asset_cfg": SceneEntityCfg("robot"),
        #     },
        # )

        self.rewards.balance_trick_flat_penalty = RewTerm(
            func=balance_trick_flat_penalty,
            weight=-2.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        
        # self.rewards.rear_feet_hop = RewTerm(
        #     func=rear_feet_hop,
        #     weight=1.0,
        #     params={
        #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*H_FOOT"),
        #         "threshold": 0.1,
        #     },
        # )

        self.rewards.track_biped_lin_vel = RewTerm(
            func=track_biped_lin_vel_exp,
            weight=1.0,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
        )

        self.rewards.track_biped_ang_vel = RewTerm(
            func=track_biped_ang_vel_exp,
            weight=0.5,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
        )

        self.rewards.is_alive = RewTerm(func=is_alive, weight=0.5)

        # replace the default UniformVelocityCommand with the biped-aware version
        self.commands.base_velocity = BipedBalanceVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.02,
            rel_heading_envs=1.0,
            heading_command=True,
            heading_control_stiffness=0.5,
            debug_vis=True,
            ranges=BipedBalanceVelocityCommandCfg.Ranges(
                lin_vel_z=(-1.0, 1.0),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_x=(-1.0, 1.0),
                heading=(-math.pi, math.pi),
            ),
        )

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no height scan
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None


class AnymalDFlatBipedBalanceEnvCfg_PLAY(AnymalDFlatBipedBalanceEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.base_external_force_torque = None
        self.events.push_robot = None

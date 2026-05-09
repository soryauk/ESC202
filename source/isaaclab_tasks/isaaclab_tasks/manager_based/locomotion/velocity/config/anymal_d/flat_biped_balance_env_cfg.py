# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_contrib import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards import (  # ESC202
    feet_biped_balance_air_time,
    balance_trick_penalty,
    balance_trick_tilt_reward,
    rear_feet_hop,
)
from isaaclab.managers import RewardTermCfg as RewTerm

from .rough_env_cfg import AnymalDRoughEnvCfg


@configclass
class AnymalDFlatBipedBalanceEnvCfg(AnymalDRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # override rewards
        self.rewards.lin_vel_z_l2.weight = 0.0
        self.rewards.ang_vel_xy_l2.weight = 0.0
        self.rewards.dof_torques_l2.weight = 0.0
        self.rewards.dof_acc_l2.weight = 0.0
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.dof_pos_limits.weight = 0.0
        
        self.rewards.balance_trick_penalty = RewTerm(
            func=balance_trick_penalty,
            weight=-1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"),
                "knee_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*SHANK"),
            },
        )

        self.rewards.balance_trick_tilt_reward = RewTerm(
            func=balance_trick_tilt_reward,
            weight=1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
        
        self.rewards.rear_feet_hop = RewTerm(
            func=rear_feet_hop,
            weight=1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*H_FOOT"),
                "threshold": 0.25,
            },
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

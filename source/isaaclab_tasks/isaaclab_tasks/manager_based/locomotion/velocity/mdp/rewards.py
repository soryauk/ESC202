# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to define rewards for the learning environment.

The functions can be passed to the :class:`isaaclab.managers.RewardTermCfg` object to
specify the reward function and its parameters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_air_time(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward

# redundant to balance_trick_penalty
# def feet_biped_balance_air_time(
#     env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
#     """Reward long steps taken by the feet using L2-kernel.

#     This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
#     that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
#     the time for which the feet are in the air.

#     If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
#     """
#     # extract the used quantities (to enable type-hinting)
#     contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
#     # compute the reward
#     is_contact_mask = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids] > 0.0 # shape (num_envs, num_feet)
#     is_contact_mask_more_than_two_feet = is_contact_mask.sum(dim=1) > 2 # shape (num_envs,)
   
#     # no reward for zero command
#     reward = is_contact_mask_more_than_two_feet
#     return reward


def balance_trick_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize foot contact patterns that are not a valid hind-two-foot biped balance.

    Returns values in [0.0, 2.0] — apply with a negative weight externally.

      0.0: exactly LH+RH in contact      (perfect)
      0.5: exactly two feet, wrong pair  (wrong combo)
      1.0: exactly one foot in contact
      1.5: three feet in contact
      2.0: four feet or no contact
    """

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    assert isinstance(contact_sensor, ContactSensor)
    body_ids = sensor_cfg.body_ids
    assert body_ids is not None
    contact = contact_sensor.data.net_forces_w[:, body_ids, :].norm(dim=-1) > 1.0

    # body_ids order follows alphabetical match of ".*FOOT": LF=0, LH=1, RF=2, RH=3
    lh = contact[:, 1]
    rh = contact[:, 3]

    num_contact = contact.sum(dim=1).float()
    two_feet    = num_contact == 2
    perfect     = two_feet & lh & rh

    penalty = torch.full_like(num_contact, 2.0)
    penalty[num_contact == 3]    = 1.5
    penalty[num_contact == 1]    = 1.0
    penalty[two_feet & ~perfect] = 0.5
    penalty[perfect]             = 0.0

    return penalty


def front_feet_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize ground contact on the front feet (LF, RF).

    Returns values in [0.0, 2.0] — apply with a negative weight externally.
    body_ids order follows alphabetical match of ".*FOOT": LF=0, LH=1, RF=2, RH=3.
    Each front foot in contact adds 1.0.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    assert isinstance(contact_sensor, ContactSensor)
    body_ids = sensor_cfg.body_ids
    assert body_ids is not None
    net_forces_w = contact_sensor.data.net_forces_w
    assert net_forces_w is not None
    contact = net_forces_w[:, body_ids, :].norm(dim=-1) > 1.0
    return contact[:, [0, 2]].sum(dim=1).float()


def front_feet_height_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    threshold: float = 1.5,
) -> torch.Tensor:
    """Reward height of the front feet, capped at threshold per foot.

    Pass asset_cfg with body_names matching only the front feet (e.g. '.*F_FOOT').
    Each foot's world-frame Z is clamped to [0, threshold] before summing,
    so lifting a foot above threshold gives no extra reward. Max = 2 * threshold.
    """
    asset = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    assert body_ids is not None
    heights = asset.data.body_pos_w[:, body_ids, 2].clamp(min=0.0, max=threshold)
    return heights.sum(dim=1)


def limb_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    knee_sensor_cfg: SceneEntityCfg | None = None,
    knee_contact_penalty: float = 1.0,
    shoulder_sensor_cfg: SceneEntityCfg | None = None,
    shoulder_contact_penalty: float = 1.0,
    leg_switch_penalty: float = 1.0,
) -> torch.Tensor:
    """Penalize the agent for leaning on knees/shoulders and for switching stance foot.

    Returns a positive penalty value — use with a negative reward weight.

      +knee_contact_penalty     per knee (shank) touching the ground
      +shoulder_contact_penalty per shoulder (hip) touching the ground
      +leg_switch_penalty       once per step any foot first lifts off
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    assert isinstance(contact_sensor, ContactSensor)
    body_ids = sensor_cfg.body_ids
    assert body_ids is not None
    contact = contact_sensor.data.net_forces_w[:, body_ids, :].norm(dim=-1) > 1.0

    penalty = torch.zeros(env.num_envs, device=env.device)

    if knee_sensor_cfg is not None:
        knee_body_ids = knee_sensor_cfg.body_ids
        if knee_body_ids is not None:
            knee_sensor = env.scene.sensors[knee_sensor_cfg.name]
            if isinstance(knee_sensor, ContactSensor) and knee_sensor.data.net_forces_w is not None:
                knee_contact = knee_sensor.data.net_forces_w[:, knee_body_ids, :].norm(dim=-1) > 1.0
                penalty += knee_contact.sum(dim=1).float() * knee_contact_penalty

    if shoulder_sensor_cfg is not None:
        shoulder_body_ids = shoulder_sensor_cfg.body_ids
        if shoulder_body_ids is not None:
            shoulder_sensor = env.scene.sensors[shoulder_sensor_cfg.name]
            if isinstance(shoulder_sensor, ContactSensor) and shoulder_sensor.data.net_forces_w is not None:
                shoulder_contact = shoulder_sensor.data.net_forces_w[:, shoulder_body_ids, :].norm(dim=-1) > 1.0
                penalty += shoulder_contact.sum(dim=1).float() * shoulder_contact_penalty

    # body_ids order follows alphabetical match of ".*FOOT": LF=0, LH=1, RF=2, RH=3.
    # Only front feet (LF, RF) liftoffs are penalized; hind feet are free to hop.
    # air_time = contact_sensor.data.current_air_time[:, body_ids]
    # just_lifted = ~contact & (air_time < env.step_dt)
    # front_just_lifted = just_lifted[:, [0, 2]].any(dim=1)
    # penalty += front_just_lifted.float() * leg_switch_penalty

    return penalty


def balance_trick_tilt_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    upright_stance_reward: float = 1.0,
    balance_time_threshold: float = 0.3,    # ESC202 von 2.0 auf 0.3
    stillness_std: float = 1.0,
) -> torch.Tensor:
    """Reward upright posture sustained on the two hind feet.

    Returns values in [0.0, 1.0] — apply with a positive weight.

    Reward is the product of four terms, so the agent must hit *and hold* the
    pose to earn it:
      - uprightness:  |projected_gravity_b.x|, peaks at 1 when pitched 90°
      - perfect gate: exactly LH+RH in contact (hind-feet biped stance)
      - duration:     min(LH, RH) continuous contact time, ramped linearly to 1
                      over balance_time_threshold seconds (lifting a hind foot
                      resets it to 0)
      - stillness:    exp(-|body_ang_vel|^2 / stillness_std^2), so toppling-over
                      angular velocity kills the reward even mid-pose
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    assert isinstance(contact_sensor, ContactSensor)
    body_ids = sensor_cfg.body_ids
    assert body_ids is not None
    net_forces_w = contact_sensor.data.net_forces_w
    assert net_forces_w is not None
    contact = net_forces_w[:, body_ids, :].norm(dim=-1) > 1.0

    # body_ids order follows alphabetical match of ".*FOOT": LF=0, LH=1, RF=2, RH=3
    lh = contact[:, 1]
    rh = contact[:, 3]
    num_contact = contact.sum(dim=1).float()
    perfect = (num_contact == 2) & lh & rh

    current_contact_time = contact_sensor.data.current_contact_time
    assert current_contact_time is not None
    contact_time = current_contact_time[:, body_ids]
    hind_contact_time = torch.minimum(contact_time[:, 1], contact_time[:, 3])
    duration = (hind_contact_time / balance_time_threshold).clamp(0.0, 1.0)

    asset = env.scene[asset_cfg.name]
    uprightness = asset.data.projected_gravity_b[:, 0].abs()
    ang_vel_sq = asset.data.root_ang_vel_b.square().sum(dim=-1)
    stillness = torch.exp(-ang_vel_sq / stillness_std**2)

    return uprightness * upright_stance_reward * perfect.float() * duration * stillness


def balance_trick_flat_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    flatness_penalty: float = 1.0,
) -> torch.Tensor:
    """Penalize non-head-up orientation. Apply with a negative weight.

    Uses signed projected_gravity_b[:, 0]. With body X = forward (head direction),
    proj_grav_b[0] = -1 when head is up, 0 when horizontal, +1 when head is down.
    Penalty = (1 + proj_grav_b[0]).clamp(min=0): 0 at head-up biped, 1 at horizontal,
    2 at head-down face-plant.
    """
    asset = env.scene[asset_cfg.name]
    return (1.0 + asset.data.projected_gravity_b[:, 0]).clamp(min=0.0) * flatness_penalty


def feet_air_time_positive_biped(env, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    # Penalize feet sliding
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]

    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def track_lin_vel_xy_yaw_frame_exp(
    env, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity aligned
    robot frame using an exponential kernel.
    """
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    # extract the used quantities (to enable type-hinting)
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def stand_still_joint_deviation_l1(
    env, command_name: str, command_threshold: float = 0.06, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize offsets from the default joint positions when the command is very small."""
    command = env.command_manager.get_command(command_name)
    # Penalize motion when command is nearly zero.
    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.norm(command[:, :2], dim=1) < command_threshold)


def rear_feet_hop(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward rear feet for hopping by accumulating air time before each ground contact.

    On each step where a rear foot makes first contact with the ground, it receives
    (last_air_time - threshold). Longer hops above the threshold yield higher reward.
    Pass sensor_cfg with body_names matching only the rear/hind feet (e.g. '.*H_FOOT').
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    return torch.sum((last_air_time - threshold) * first_contact, dim=1)


def track_biped_lin_vel_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track linear velocity commands for an upright biped (body pitched 90°).

    Reads command[:, 0] = lin_vel_z (body Z, forward/backward) and
         command[:, 1] = lin_vel_y (body Y, sideways)
    and compares against root_lin_vel_b[:, [2, 1]] (body Z and Y velocities).
    """
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    vel_error = torch.sum(
        torch.square(command[:, :2] - asset.data.root_lin_vel_b[:, [2, 1]]), dim=1
    )
    return torch.exp(-vel_error / std**2)


def track_biped_ang_vel_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track angular velocity command for an upright biped (body pitched 90°).

    Reads command[:, 2] = ang_vel_x (around body X = world-Z yaw when upright)
    and compares against root_ang_vel_b[:, 0] (body X angular velocity).
    """
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(command[:, 2] - asset.data.root_ang_vel_b[:, 0])
    return torch.exp(-ang_vel_error / std**2)
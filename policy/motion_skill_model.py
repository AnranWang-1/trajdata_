"""
Motion Planning Model for ASAPRL.

This module provides the motion skill model that converts
latent actions (lat1, yaw1, v1) into executable trajectories.

Ported from dg_our/tbsim/models/policy/planning_model.py
"""

import math
import numpy as np


class PathParam:
    """
    Cubic polynomial curve path planner.

    lat = a0 + a1 * lon + a2 * lon^2 + a3 * lon^3

    Args:
        lat0: current lateral position
        yaw0: current yaw angle (degrees)
        lon1: ending longitudinal position
        lat1: ending lateral position
        yaw1: ending yaw angle (degrees)
        lon_final: longitudinal distance horizon
    """

    def __init__(self, lat0=0, yaw0=0, lon1=30, lat1=0, yaw1=0, lon_final=80):
        yaw0_rad = math.tan(yaw0 / 180 * math.pi)
        yaw1_rad = math.tan(yaw1 / 180 * math.pi)

        self.Horizon = lon1
        self.lon_final = lon_final

        self.a0 = lat0
        self.a1 = yaw0_rad
        self.a3 = (2 * yaw0_rad + self.a1 * self.Horizon + yaw1_rad * self.Horizon - 2 * lat1) / (self.Horizon ** 3)
        self.a2 = (yaw1_rad - self.a1 - 3 * self.a3 * (self.Horizon ** 2)) / (2 * self.Horizon)

        self.GetPathProfile()

    def GetPathProfile(self):
        cal_length = lambda pos: np.sum(np.sqrt(np.sum(np.square(pos[1:, :2] - pos[:-1, :2]), axis=1)), axis=0)

        self.lon = np.arange(self.Horizon * 10) / 10
        self.lat = self.a0 + self.a1 * self.lon + self.a2 * (self.lon ** 2) + self.a3 * (self.lon ** 3)

        self.lon = np.expand_dims(self.lon, 1)
        self.lat = np.expand_dims(self.lat, 1)

        self.yaw = np.arctan((self.lat[1:] - self.lat[:-1]) / (self.lon[1:] - self.lon[:-1])) / math.pi * 180
        self.yaw = np.vstack((self.yaw, self.yaw[-1]))

        self.path = np.hstack((self.lon, self.lat, self.yaw))
        self.path_length = [cal_length(self.path[:i + 1, :2]) for i in range(len(self.path - 1))]

    def GetPosFromLength(self, s):
        cal_length = lambda pos: np.sum(np.sqrt(np.sum(np.square(pos[1:, :2] - pos[:-1, :2]), axis=1)), axis=0)

        if self.path_length[-1] < s:
            return None

        matched_ind = min(np.where(np.array(self.path_length) - s >= 0)[0])
        if matched_ind == 0:
            return self.path[:1, :]
        else:
            pos = np.zeros((1, 3))
            percent = (s - cal_length(self.path[:matched_ind, :])) / cal_length(self.path[matched_ind - 1:matched_ind + 1, :])
            pos[0, 0] = self.path[matched_ind - 1, 0] + percent * (self.path[matched_ind, 0] - self.path[matched_ind - 1, 0])
            pos[0, 1] = self.path[matched_ind - 1, 1] + percent * (self.path[matched_ind, 1] - self.path[matched_ind - 1, 1])
            pos[0, 2] = self.path[matched_ind - 1, 2] + percent * (self.path[matched_ind, 2] - self.path[matched_ind - 1, 2])
            return pos


class SpeedParam:
    """
    Cubic polynomial speed profile planner.

    v = a0 + a1 * t + a2 * t^2 + a3 * t^3

    Args:
        v0: current speed
        acc0: current acceleration
        v1: ending speed
        acc1: ending acceleration
        stop_time: brake time (for 'stop' pattern)
        speed_pattern: 'forward1', 'forward2', or 'stop'
        T: time horizon
    """

    def __init__(self, v0=0, acc0=0, v1=0, acc1=0, stop_time=1, speed_pattern='forward2', T=3):
        self.T = T
        self.stop_time = stop_time
        self.speed_pattern = speed_pattern

        if self.speed_pattern == 'forward1':
            self.a0 = v0
            self.a1 = acc0
            self.a3 = (self.a1 * T + 2 * self.a0 - 2 * v1) / (T ** 3)
            self.a2 = (-self.a1 - 3 * self.a3 * (T ** 2)) / (2 * T)
        elif self.speed_pattern == 'forward2':
            self.a0 = v0
            self.a1 = acc0
            self.a3 = (self.a1 * T + 2 * self.a0 - 2 * v1) / (T ** 3)
            self.a2 = (acc1 - self.a1 - 3 * self.a3 * (T ** 2)) / (2 * T)
        else:  # 'stop' pattern
            self.a0 = v0
            self.a1 = acc0
            self.a3 = (2 * self.a0 + self.a1 * stop_time) / (stop_time ** 3)
            self.a2 = (-self.a1 - 3 * self.a3 * stop_time ** 2) / (2 * stop_time)

        self.pts_10 = []
        self.pts_0 = []

        self.GetSpeedProfile()

    def GetSpeedProfile(self):
        if 'forward' in self.speed_pattern:
            self.t = np.arange((self.T + 0.1) * 10) / 10
            self.s = self.a0 + self.a1 * self.t + self.a2 * (self.t ** 2) + self.a3 * (self.t ** 3)
        else:
            t = np.arange((self.stop_time + 0.1) * 10) / 10
            s = self.a0 + self.a1 * t + self.a2 * (t ** 2) + self.a3 * (t ** 3)

            self.t = np.arange(int((self.T + 0.1) * 10)) / 10
            self.s = np.array([s[i] if i < len(s) else 0 for i in range(int((self.T + 0.1) * 10))])

        return self.t, self.s

    def GetSpeed(self, t):
        if t > self.T:
            raise Exception('GetSpeed method: The specified time exceeds the time horizon')

        if 'forward' in self.speed_pattern:
            return self.a0 + self.a1 * t + self.a2 * (t ** 2) + self.a3 * (t ** 3)
        else:
            if t <= self.stop_time:
                return self.a0 + self.a1 * t + self.a2 * (t ** 2) + self.a3 * (t ** 3)
            else:
                return 0

    def GetDistance(self, t):
        if t > self.T + 0.01:
            raise Exception('GetDistance method: The specified time exceeds the time horizon')

        if 'forward' in self.speed_pattern:
            return 1.0 / 4.0 * self.a3 * pow(t, 4) + 1.0 / 3.0 * self.a2 * pow(t, 3) + 1.0 / 2.0 * self.a1 * pow(t, 2) + self.a0 * t
        else:
            if t <= self.stop_time:
                return 1.0 / 4.0 * self.a3 * pow(t, 4) + 1.0 / 3.0 * self.a2 * pow(t, 3) + 1.0 / 2.0 * self.a1 * pow(t, 2) + self.a0 * t
            else:
                return 1.0 / 4.0 * self.a3 * pow(self.stop_time, 4) + 1.0 / 3.0 * self.a2 * pow(self.stop_time, 3) + 1.0 / 2.0 * self.a1 * pow(self.stop_time, 2) + self.a0 * self.stop_time


def dynamic_constraint(lat1, yaw1, current_v, current_a, v1, T=3, lon1=30):
    """Apply dynamic constraints to motion parameters."""
    # Turning constraint
    min_turning_radius = 8
    if lon1 <= min_turning_radius:
        lat1 = np.clip(lat1, -lon1, lon1)

    # Acceleration constraint
    max_acc = 2
    v1 = np.clip(v1, current_v - T * max_acc, current_v + T * max_acc)

    return lat1, yaw1, current_v, current_a, v1


def dist_constraint(dist_lst):
    """Constrain distance progression to be smooth."""
    max_diff = 1
    negative_value = 0

    negative_info = {}
    exceed_info = {}
    dist_array = np.array(dist_lst)
    dist_diff = dist_array[1:] - dist_array[:-1]

    for i in np.where(dist_diff < negative_value)[0]:
        negative_info[i + 1] = dist_diff[i]
    for i in np.where(dist_diff > max_diff)[0]:
        exceed_info[i + 1] = dist_diff[i] - max_diff

    for step, value in negative_info.items():
        dist_array[step:] -= value
    for step, value in exceed_info.items():
        dist_array[step:] -= value

    return dist_array.tolist()


def motion_skill_model(lat1, yaw1, current_v, current_a, v1, horizon=3):
    """
    Convert latent actions into a trajectory.

    Args:
        lat1: lateral displacement at horizon
        yaw1: yaw angle change at horizon (degrees)
        current_v: current velocity
        current_a: current acceleration
        v1: target velocity at horizon
        horizon: time horizon (seconds)

    Returns:
        traj: trajectory array [horizon+1, 4] with columns [lon, lat, yaw, speed]
        lat1: constrained lateral displacement
        yaw1: constrained yaw change
        v1: constrained target velocity
    """
    lat1, yaw1, current_v, current_a, v1 = dynamic_constraint(lat1, yaw1, current_v, current_a, v1, horizon)

    # Generate path
    path = PathParam(lat0=0, yaw0=0, lon1=30, lat1=lat1, yaw1=yaw1)

    # Generate speed profile
    speed_profile = SpeedParam(v0=current_v, acc0=current_a, v1=v1, speed_pattern='forward2', T=horizon)

    # Calculate distance traveled at each timestep
    dist_lst = []
    for t in [0.1 * step for step in range(horizon + 1)]:
        dist_lst.append(speed_profile.GetDistance(t))
    dist_lst = dist_constraint(dist_lst)

    # Project distances onto path to get trajectory
    traj = np.zeros((horizon + 1, 4))
    for dist_num, s in enumerate(dist_lst):
        pos = path.GetPosFromLength(s)
        if pos is not None:
            traj[dist_num, :3] = pos[0]

    # Calculate speed from position differences
    traj[:-1, 3] = np.sqrt(np.sum(np.square(traj[1:, :2] - traj[:-1, :2]), axis=1)) * 10
    traj[-1, 3] = traj[-2, 3]
    traj[:, [2, 3]] = traj[:, [3, 2]]  # Swap columns: [lon, lat, speed, yaw]

    return traj, lat1, yaw1, v1
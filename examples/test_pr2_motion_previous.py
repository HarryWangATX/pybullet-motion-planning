#!/usr/bin/env python

from __future__ import print_function

import os

import pybullet as p
import time
import numpy as np

from pybullet_tools.pr2_utils import TOP_HOLDING_LEFT_ARM, PR2_URDF, DRAKE_PR2_URDF, TURTLE_URDF, \
    SIDE_HOLDING_LEFT_ARM, PR2_GROUPS, open_arm, get_disabled_collisions, REST_LEFT_ARM, rightarm_from_leftarm
from pybullet_tools.utils import set_base_values, joint_from_name, quat_from_euler, set_joint_position, set_pose, \
    set_joint_positions, add_data_path, connect, plan_base_motion, plan_joint_motion, enable_gravity, \
    joint_controller, dump_body, load_model, joints_from_names, wait_if_gui, disconnect, get_joint_positions, \
    get_link_pose, link_from_name, HideOutput, get_pose, wait_if_gui, load_pybullet, set_quat, Euler, PI, RED, add_line, \
    wait_for_duration, LockRenderer, base_aligned_z, Point, set_point, get_aabb, stable_z_on_aabb, AABB, join_paths, \
    get_parent_dir

# TODO: consider making this a function
SLEEP = None  # None | 0.05


def test_base_motion(pr2, base_start, base_goal, obstacles=[]):
    # disabled_collisions = get_disabled_collisions(pr2)
    set_base_values(pr2, base_start)
    wait_if_gui('Plan Base?')
    base_limits = ((-2.5, -2.5), (2.5, 2.5))
    with LockRenderer(lock=False):
        base_path = plan_base_motion(pr2, base_goal, base_limits, obstacles=obstacles)
    if base_path is None:
        print('Unable to find a base path')
        return
    print(len(base_path))
    for bq in base_path:
        set_base_values(pr2, bq)
        if SLEEP is None:
            wait_if_gui('Continue?')
        else:
            wait_for_duration(SLEEP)


def test_drake_base_motion(pr2, base_start, base_goal, obstacles, rect_1, rect_2):
    # TODO: combine this with test_arm_motion
    """
    Drake's PR2 URDF has explicit base joints
    """

    print(rect_1, rect_2)

    planning_times = []
    execution_steps = []

    disabled_collisions = get_disabled_collisions(pr2)
    base_joints = [joint_from_name(pr2, name) for name in PR2_GROUPS['base']]
    set_joint_positions(pr2, base_joints, base_start)
    base_joints = base_joints[:2]
    base_goal = base_goal[:len(base_joints)]
    wait_if_gui('Plan Base?')

    start_time = time.time()
    with LockRenderer(lock=False):
        # TODO: add multiple rectangles in interval_generator
        # TODO: fix collision fn, all_between

        base_path = plan_joint_motion(pr2, base_joints, base_goal, custom_limits={0: rect_1,
                                                                                  1: rect_2},
                                      obstacles=obstacles,
                                      disabled_collisions=disabled_collisions)
    if base_path is None:
        print('Unable to find a base path')
        return None, None

    end_time = time.time()

    print("Time", end_time - start_time)
    print(len(base_path))
    planning_times.append(end_time - start_time)
    execution_steps.append(len(base_path))

    return planning_times, execution_steps


#####################################

def test_arm_motion(pr2, left_joints, arm_goal):
    disabled_collisions = get_disabled_collisions(pr2)
    wait_if_gui('Plan Arm?')
    with LockRenderer(lock=False):
        arm_path = plan_joint_motion(pr2, left_joints, arm_goal, disabled_collisions=disabled_collisions)
    if arm_path is None:
        print('Unable to find an arm path')
        return
    print(len(arm_path))
    for q in arm_path:
        set_joint_positions(pr2, left_joints, q)
        # wait_if_gui('Continue?')
        wait_for_duration(0.01)


def test_arm_control(pr2, left_joints, arm_start):
    wait_if_gui('Control Arm?')
    real_time = False
    enable_gravity()
    p.setRealTimeSimulation(real_time)
    for _ in joint_controller(pr2, left_joints, arm_start):
        if not real_time:
            p.stepSimulation()
        # wait_for_duration(0.01)


#####################################

def test_ikfast(pr2):
    from pybullet_tools.ikfast.pr2.ik import get_tool_pose, get_ik_generator
    left_joints = joints_from_names(pr2, PR2_GROUPS['left_arm'])
    # right_joints = joints_from_names(pr2, PR2_GROUPS['right_arm'])
    torso_joints = joints_from_names(pr2, PR2_GROUPS['torso'])
    torso_left = torso_joints + left_joints
    print(get_link_pose(pr2, link_from_name(pr2, 'l_gripper_tool_frame')))
    # print(forward_kinematics('left', get_joint_positions(pr2, torso_left)))
    print(get_tool_pose(pr2, 'left'))

    arm = 'left'
    pose = get_tool_pose(pr2, arm)
    generator = get_ik_generator(pr2, arm, pose, torso_limits=False)
    for i in range(100):
        solutions = next(generator)
        print(i, len(solutions))
        for q in solutions:
            set_joint_positions(pr2, torso_left, q)
            wait_if_gui()


#####################################

def main(use_pr2_drake=True):
    connect(use_gui=True)
    add_data_path()

    MODEL_DIRECTORY = join_paths(get_parent_dir(__file__), os.pardir, 'models/')
    ROOM_FLOOR = join_paths(MODEL_DIRECTORY, 'rooms.urdf')

    plane = p.loadURDF("plane.urdf")
    # short_wall_open_mid = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_open_mid_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_open_mid_2 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_open_out_1 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    short_wall_open_out_2 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    center_beam_mid = load_pybullet("models/center_piece.urdf", fixed_base=True)
    center_beam_1 = load_pybullet("models/center_piece.urdf", fixed_base=True)
    center_beam_2 = load_pybullet("models/center_piece.urdf", fixed_base=True)
    center_beam_3 = load_pybullet("models/center_piece.urdf", fixed_base=True)
    center_beam_4 = load_pybullet("models/center_piece.urdf", fixed_base=True)
    infeasible_wall_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    infeasible_wall_2 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    infeasible_wall_3 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    infeasible_wall_4 = load_pybullet("models/short_wall.urdf", fixed_base=True)

    short_wall_sec_mid = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_mid_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_mid_2 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_out_1 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    short_wall_sec_out_2 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    short_wall_sec_f = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_mid_1_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_mid_2_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_out_1_1 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    short_wall_sec_out_2_1 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    short_wall_sec_f_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_mid_1_1_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_mid_2_1_1 = load_pybullet("models/short_wall.urdf", fixed_base=True)
    short_wall_sec_out_1_1_1 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    short_wall_sec_out_2_1_1 = load_pybullet("models/shorter_wall.urdf", fixed_base=True)
    room_beam_left = load_pybullet("models/beam.urdf", fixed_base=True)
    room_beam_right = load_pybullet("models/beam.urdf", fixed_base=True)
    room_left_half_1 = load_pybullet("models/half_beam.urdf", fixed_base=True)
    room_left_half_2 = load_pybullet("models/half_beam.urdf", fixed_base=True)
    room_right_half_1 = load_pybullet("models/half_beam.urdf", fixed_base=True)
    room_right_half_2 = load_pybullet("models/half_beam.urdf", fixed_base=True)
    long_box_1 = load_pybullet("models/long_box.urdf", fixed_base=True)
    long_box_2 = load_pybullet("models/long_box.urdf", fixed_base=True)
    left_box_1 = load_pybullet("models/box.urdf", fixed_base=True)
    left_box_2 = load_pybullet("models/box.urdf", fixed_base=True)
    left_box_3 = load_pybullet("models/box.urdf", fixed_base=True)
    right_box_1 = load_pybullet("models/box.urdf", fixed_base=True)
    right_box_2 = load_pybullet("models/box.urdf", fixed_base=True)
    right_box_3 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_1 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_2 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_3 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_4 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_5 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_6 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_7 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_8 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_9 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_10 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_11 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_12 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_13 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_box_14 = load_pybullet("models/box.urdf", fixed_base=True)
    worst_long_1 = load_pybullet("models/long_box.urdf", fixed_base=True)
    worst_long_2 = load_pybullet("models/long_box.urdf", fixed_base=True)

    extra_1 = load_pybullet("models/box.urdf", fixed_base=True)
    extra_2 = load_pybullet("models/box.urdf", fixed_base=True)

    set_point(extra_1, Point(4, 0, 0.5))
    set_point(extra_2, Point(7, 2, 0.5))

    # set starting wall
    # set_point(short_wall_open_mid, Point(2, 0, 0.15))
    # set_quat(short_wall_open_mid, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_open_mid_1, Point(2, 8, 0.15))
    set_quat(short_wall_open_mid_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_open_mid_2, Point(2, -8, 0.15))
    set_quat(short_wall_open_mid_2, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_open_out_1, Point(2, 14.5, 0.15))
    set_quat(short_wall_open_out_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_open_out_2, Point(2, -14.5, 0.15))
    set_quat(short_wall_open_out_2, quat_from_euler(Euler(yaw=PI / 2)))

    set_point(short_wall_sec_mid, Point(12, 0, 0.15))
    set_quat(short_wall_sec_mid, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_mid_1, Point(12, 8, 0.15))
    set_quat(short_wall_sec_mid_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_mid_2, Point(12, -8, 0.15))
    set_quat(short_wall_sec_mid_2, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_out_1, Point(12, 14.5, 0.15))
    set_quat(short_wall_sec_out_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_out_2, Point(12, -14.5, 0.15))
    set_quat(short_wall_sec_out_2, quat_from_euler(Euler(yaw=PI / 2)))

    set_point(short_wall_sec_f, Point(22, 0, 0.15))
    set_quat(short_wall_sec_f, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_mid_1_1, Point(22, 8, 0.15))
    set_quat(short_wall_sec_mid_1_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_mid_2_1, Point(22, -8, 0.15))
    set_quat(short_wall_sec_mid_2_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_out_1_1, Point(22, 14.5, 0.15))
    set_quat(short_wall_sec_out_1_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_out_2_1, Point(22, -14.5, 0.15))
    set_quat(short_wall_sec_out_2_1, quat_from_euler(Euler(yaw=PI / 2)))

    set_point(short_wall_sec_f_1, Point(32, 0, 0.15))
    set_quat(short_wall_sec_f_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_mid_1_1_1, Point(32, 8, 0.15))
    set_quat(short_wall_sec_mid_1_1_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_mid_2_1_1, Point(32, -8, 0.15))
    set_quat(short_wall_sec_mid_2_1_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_out_1_1_1, Point(32, 14.5, 0.15))
    set_quat(short_wall_sec_out_1_1_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(short_wall_sec_out_2_1_1, Point(32, -14.5, 0.15))
    set_quat(short_wall_sec_out_2_1_1, quat_from_euler(Euler(yaw=PI / 2)))

    set_point(center_beam_mid, Point(27, 0, 0.15))
    set_point(center_beam_1, Point(17, 8, 0.15))
    set_point(center_beam_2, Point(17, -8, 0.15))
    set_point(center_beam_3, Point(17, 16, 0.15))
    set_point(center_beam_4, Point(17, -16, 0.15))

    set_point(room_beam_left, Point(17, 6.5, 0.15))
    set_point(room_left_half_1, Point(15, 4.75, 0.15))
    set_quat(room_left_half_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(room_left_half_2, Point(18, 2, 0.15))
    set_quat(room_left_half_2, quat_from_euler(Euler(yaw=PI / 2)))

    set_point(room_beam_right, Point(7, -6.5, 0.15))
    set_point(room_right_half_1, Point(5, -4.75, 0.15))
    set_quat(room_right_half_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(room_right_half_2, Point(8, -2, 0.15))
    set_quat(room_right_half_2, quat_from_euler(Euler(yaw=PI / 2)))

    set_point(long_box_1, Point(27, 3.5, 0.5))
    set_quat(long_box_1, quat_from_euler(Euler(yaw=PI / 4)))
    set_point(long_box_2, Point(27, -3.5, 0.5))
    set_quat(long_box_2, quat_from_euler(Euler(yaw=-PI / 4)))

    set_point(left_box_1, Point(9.5, 4, 0.5))
    set_point(left_box_2, Point(5, 3, 0.5))
    set_point(left_box_3, Point(8, 6, 0.5))

    set_point(right_box_1, Point(19.5, -4, 0.5))
    set_point(right_box_2, Point(15, -3, 0.5))
    set_point(right_box_3, Point(18, -6, 0.5))

    set_point(worst_box_1, Point(19.5, -12, 0.5))
    set_point(worst_box_2, Point(15, -13, 0.5))
    set_point(worst_box_3, Point(18, -10, 0.5))

    set_point(worst_box_4, Point(9.5, -12, 0.5))
    set_point(worst_box_5, Point(5, -11, 0.5))
    set_point(worst_box_6, Point(8, -14, 0.5))

    set_point(worst_box_7, Point(7.5, -10, 0.5))
    set_point(worst_box_8, Point(17.5, -14, 0.5))

    set_point(worst_box_9, Point(25, -12, 0.5))
    set_point(worst_box_10, Point(29, -12, 0.5))

    set_point(worst_box_11, Point(5, -12.5, 0.5))
    set_point(worst_box_12, Point(10, -10, 0.5))
    set_point(worst_box_13, Point(15, -11.5, 0.5))
    set_point(worst_box_14, Point(20, -14, 0.5))

    set_point(worst_long_1, Point(4.75, -14.75, 0.5))
    set_quat(worst_long_1, quat_from_euler(Euler(yaw=-PI / 10)))
    set_point(worst_long_2, Point(14.75, -9.25, 0.5))
    set_quat(worst_long_2, quat_from_euler(Euler(yaw=PI / 10)))


    set_point(infeasible_wall_1, Point(24, 11, 0.5))
    set_point(infeasible_wall_2, Point(26, 13, 0.5))
    set_point(infeasible_wall_3, Point(28, 11, 0.5))
    set_point(infeasible_wall_4, Point(30, 13, 0.5))

    set_quat(infeasible_wall_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_quat(infeasible_wall_2, quat_from_euler(Euler(yaw=PI / 2)))
    set_quat(infeasible_wall_3, quat_from_euler(Euler(yaw=PI / 2)))
    set_quat(infeasible_wall_4, quat_from_euler(Euler(yaw=PI / 2)))

    # table/table.urdf, table_square/table_square.urdf, cube.urdf, block.urdf, door.urdf
    obstacles = [worst_long_1, short_wall_open_mid_1, short_wall_open_mid_2, short_wall_open_out_1,
                 short_wall_open_out_2, center_beam_mid, center_beam_1, center_beam_2, center_beam_3, center_beam_4,
                 short_wall_sec_mid, short_wall_sec_mid_1, short_wall_sec_mid_2, short_wall_sec_out_1,
                 short_wall_sec_out_2, short_wall_sec_f, short_wall_sec_mid_1_1, short_wall_sec_mid_2_1,
                 short_wall_sec_out_1_1, short_wall_sec_out_2_1, short_wall_sec_f_1, short_wall_sec_mid_1_1_1,
                 short_wall_sec_mid_2_1_1, short_wall_sec_out_1_1_1, short_wall_sec_out_2_1_1, room_beam_left,
                 room_beam_right, room_left_half_1, room_left_half_2, room_right_half_1, room_right_half_2, long_box_1,
                 long_box_2, left_box_1, left_box_2, left_box_3, right_box_1, right_box_2, right_box_3, worst_box_1,
                 worst_box_2, worst_box_3, worst_box_4, worst_box_5, worst_box_6, worst_box_7, worst_box_8, worst_box_9,
                 worst_box_10, worst_box_11, worst_box_12, worst_box_13, worst_box_14, infeasible_wall_1, infeasible_wall_2, infeasible_wall_3, infeasible_wall_4,
                 extra_1, extra_2]

    pr2_urdf = DRAKE_PR2_URDF if use_pr2_drake else PR2_URDF
    with HideOutput():
        pr2 = load_model(pr2_urdf, fixed_base=True)  # TODO: suppress warnings?
    dump_body(pr2)

    z = base_aligned_z(pr2)
    print(z)
    # z = stable_z_on_aabb(pr2, AABB(np.zeros(3), np.zeros(3)))
    print(z)

    set_point(pr2, Point(z=z))
    print(get_aabb(pr2))
    # wait_if_gui()

    base_start = (-5, -15, 0)
    base_goal = (-4, -9, 0)
    # test_ikfast(pr2)

    left_joints = joints_from_names(pr2, PR2_GROUPS['left_arm'])
    right_joints = joints_from_names(pr2, PR2_GROUPS['right_arm'])
    torso_joints = joints_from_names(pr2, PR2_GROUPS['torso'])
    set_joint_positions(pr2, left_joints, REST_LEFT_ARM)
    set_joint_positions(pr2, right_joints, rightarm_from_leftarm(REST_LEFT_ARM))
    set_joint_positions(pr2, torso_joints, [0.2])
    open_arm(pr2, 'left')

    add_line(base_start, base_goal, color=RED)
    print(base_start, base_goal)
    if use_pr2_drake:
        pt, et = test_drake_base_motion(pr2, base_start, base_goal, obstacles=obstacles,
                                        rect_1=[(-70, 20)], rect_2=[(-160, 60)])

    disconnect()


if __name__ == '__main__':
    main()

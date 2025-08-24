#!/usr/bin/env python

from __future__ import print_function

import copy
import os
import pickle

import pybullet as p
import time
import numpy as np
import argparse

from pybullet_tools.utils import set_camera_pose, VideoSaver, pairwise_collision, get_default_resolution
from pybullet_tools.pr2_utils import TOP_HOLDING_LEFT_ARM, PR2_URDF, DRAKE_PR2_URDF, TURTLE_URDF, \
    SIDE_HOLDING_LEFT_ARM, PR2_GROUPS, open_arm, get_disabled_collisions, REST_LEFT_ARM, rightarm_from_leftarm, \
    get_carry_conf, set_arm_conf, arm_conf, close_arm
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
    base_limits = ((0, 12), (-5, 40))
    with LockRenderer(lock=False):
        base_path = plan_base_motion(pr2, base_goal, base_limits, obstacles=obstacles)
    if base_path is None:
        print('Unable to find a base path')
        return
    print(len(base_path))
    return base_path
    # for bq in base_path:
    #     set_base_values(pr2, bq)
    #     if SLEEP is None:
    #         wait_if_gui('Continue?')
    #     else:
    #         wait_for_duration(SLEEP)

def base_motion(robot, base_start, base_goal, teleport=False, obstacles=[], attachments=[], custom_limits={}):
    disabled_collisions = get_disabled_collisions(robot)
    base_joints = [joint_from_name(robot, name) for name in PR2_GROUPS['base']]
    set_joint_positions(robot, base_joints, base_start)
    base_goal = base_goal[:len(base_joints)]
    # TODO: hardcoded values to increase resolutions used in extension fn

    if teleport:
        set_joint_positions(robot, base_joints, base_start)
        if any(pairwise_collision(robot, b) for b in obstacles):
            return None
        set_joint_positions(robot, base_joints, base_goal)
        if any(pairwise_collision(robot, b) for b in obstacles):
            return None
        return [base_start, base_goal]
    else:
        resolutions = np.array([2 * get_default_resolution(robot, 2), 2 * get_default_resolution(robot, 2),
                                get_default_resolution(robot, 2)])
        with LockRenderer(lock=False):
            base_path = plan_joint_motion(robot, base_joints, base_goal, obstacles=obstacles,
                                          attachments=attachments, disabled_collisions=disabled_collisions,
                                          resolutions=resolutions, custom_limits=custom_limits)
        if not base_path: set_joint_positions(robot, base_joints, base_start)
        return base_path


def test_drake_base_motion(pr2, base_start, base_goal, obstacles, rect_1, rect_2, plan_id, action_id, iteration_id):
    # TODO: combine this with test_arm_motion
    """
    Drake's PR2 URDF has explicit base joints
    """
    planning_times = []
    execution_steps = []

    num_iters = 50

    for i in range(num_iters):
        disabled_collisions = get_disabled_collisions(pr2)
        # base_joints = [joint_from_name(pr2, name) for name in PR2_GROUPS['base']]
        # set_joint_positions(pr2, base_joints, base_start)
        # base_joints = base_joints[:2]
        # base_goal = base_goal[:len(base_joints)]
        set_point(pr2, base_start)
        base_startt = copy.deepcopy(get_joint_positions(pr2, joints_from_names(pr2, PR2_GROUPS['base'])))
        print(base_startt)
        set_point(pr2, base_goal)
        base_endd = copy.deepcopy(get_joint_positions(pr2, joints_from_names(pr2, PR2_GROUPS['base'])))
        set_point(pr2, base_start)

        # wait_if_gui('Plan Base?')

        start_time = time.time()
        base_path = base_motion(pr2, base_startt, base_endd, obstacles=obstacles)
        if base_path is None:
            print('Unable to find a base path')
            continue
        else:
            return planning_times, execution_steps, base_path

        end_time = time.time()

        print("Time", end_time - start_time)
        print(len(base_path))
        planning_times.append(end_time - start_time)
        execution_steps.append(len(base_path))

    with open(f'runs/planning_times_{plan_id}_{action_id}_{iteration_id}.pkl', 'wb') as f:
        pickle.dump(planning_times, f)
    f.close()

    with open(f'runs/exec_times_{plan_id}_{action_id}_{iteration_id}.pkl', 'wb') as f:
        pickle.dump(execution_steps, f)
    f.close()


    return planning_times, execution_steps

def record_plan(robot, plan_actions, plan_paths, plan_attachments, video_fname):
    # set_camera_pose(camera_point=(1, 3, 1.75), target_point=(0.75, 2, 1))
    # set_camera_pose(camera_point=(4, 0, 3), target_point=(0, 0, 2))
    video_saver = VideoSaver(video_fname)

    for i in range(len(plan_actions)):
        for j in range(len(plan_actions[i])):
            if plan_actions[i][j] == 'base':
                for q in plan_paths[i][j]:
                    set_joint_positions(robot,
                                        [joint_from_name(robot, name) for name in PR2_GROUPS['base']], q)
                    if plan_attachments[i][j] is not None:
                        plan_attachments[i][j].assign()
                    wait_for_duration(0.02)
            elif plan_actions[i][j] == 'arm':
                for q in plan_paths[i][j]:
                    set_joint_positions(robot,
                                        [joint_from_name(robot, name) for name in PR2_GROUPS['left_arm']], q)
                    if plan_attachments[i][j] is not None:
                        plan_attachments[i][j].assign()
                    wait_for_duration(0.05)
            elif plan_actions[i][j] == 'both_arms':
                set_joint_positions(robot,
                                    [joint_from_name(robot, name) for name in PR2_GROUPS['left_arm']],
                                    plan_paths[i][j][0])
                set_joint_positions(robot,
                                    [joint_from_name(robot, name) for name in PR2_GROUPS['right_arm']],
                                    plan_paths[i][j][1])
                if plan_attachments[i][j] is not None:
                    plan_attachments[i][j].assign()
                wait_for_duration(0.05)

    video_saver.restore()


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

collisions = [[[], [], []], [[], [], []], [[], [], []], [[], [], []]]


def create_desk_computer_models(x, y, z, plan, action, add_to_collisions=True):
    desk = load_pybullet('/home/harry/Coding/MotionPlanning/office2/models/desk/meshes/desk.obj', scale=0.0015)
    set_point(desk, (x, y, z))

    computer_monitor = load_pybullet(
        '/home/harry/Coding/MotionPlanning/office2/models/computer/meshes/computer_monitor.obj',
        scale=0.01)
    set_point(computer_monitor, (x, y, z + 1.025))

    computer_tower = load_pybullet(
        '/home/harry/Coding/MotionPlanning/office2/models/computer/meshes/computer_tower.obj',
        scale=0.01)
    set_point(computer_tower, (x + 0.5, y, z + 1.025))

    chair = load_pybullet('/home/harry/Coding/MotionPlanning/office2/models/desk_chair/meshes/desk_chair.obj',
                          scale=0.01)
    set_point(chair, (x, y - 1, z))
    set_quat(chair, quat_from_euler(Euler(yaw=-PI)))

    if add_to_collisions:
        collisions[plan][action].append(desk)
        collisions[plan][action].append(computer_monitor)
        collisions[plan][action].append(computer_tower)
        collisions[plan][action].append(chair)


def create_reception_area(x, y, z, plan, action):
    reception = load_pybullet(
        '/home/harry/Coding/MotionPlanning/office/models/reception_desk/meshes/reception_desk.obj', scale=0.01)
    set_point(reception, (x, y, z))

    hangout_chair = load_pybullet(
        '/home/harry/Coding/MotionPlanning/office/models/hangout_chair/meshes/hangout_chair.obj', scale=0.01)
    set_point(hangout_chair, (x, y, z))
    set_quat(hangout_chair, quat_from_euler(Euler(yaw=PI)))

    collisions[plan][action].append(reception)
    collisions[plan][action].append(hangout_chair)


def create_conference_table(x, y, z, plan, action):
    conference_table = load_pybullet(
        '/home/harry/Coding/MotionPlanning/office2/models/conference_table_large/meshes/conference_table_large.obj',
        scale=0.01)
    set_point(conference_table, (x, y, z))

    chair_end_1 = load_pybullet('/home/harry/Coding/MotionPlanning/office2/models/desk_chair/meshes/desk_chair.obj',
                                scale=0.01)
    set_point(chair_end_1, (x - 2.5, y, z))
    set_quat(chair_end_1, quat_from_euler(Euler(yaw=PI / 2)))

    chair_end_2 = load_pybullet('/home/harry/Coding/MotionPlanning/office2/models/desk_chair/meshes/desk_chair.obj',
                                scale=0.01)
    set_point(chair_end_2, (x + 2.5, y, z))
    set_quat(chair_end_2, quat_from_euler(Euler(yaw=-PI / 2)))

    collisions[plan][action].append(conference_table)
    collisions[plan][action].append(chair_end_1)
    collisions[plan][action].append(chair_end_2)

    for i in np.arange(-1.5, 1.50001, 1):
        chair_left = load_pybullet('/home/harry/Coding/MotionPlanning/office2/models/desk_chair/meshes/desk_chair.obj',
                                   scale=0.01)
        set_point(chair_left, (x - i, y - 1, z))
        set_quat(chair_left, quat_from_euler(Euler(yaw=-PI)))

        chair_right = load_pybullet('/home/harry/Coding/MotionPlanning/office2/models/desk_chair/meshes/desk_chair.obj',
                                    scale=0.01)
        set_point(chair_right, (x - i, y + 1, z))

        collisions[plan][action].append(copy.deepcopy(chair_left))
        collisions[plan][action].append(copy.deepcopy(chair_right))


def create_coffee_table(x, y, z, plan, action):
    coffee_maker = load_pybullet(
        '/home/harry/Coding/MotionPlanning/office2/models/coffee_maker/meshes/coffee_maker.obj', scale=0.01)
    set_point(coffee_maker, (x, y, z + 0.9))

    cafe_counter = load_pybullet(
        '/home/harry/Coding/MotionPlanning/office2/models/cafe_counter/meshes/cafe_counter.obj', scale=0.01)
    set_point(cafe_counter, (x, y, z))

    collisions[plan][action].append(coffee_maker)
    collisions[plan][action].append(cafe_counter)


def make_office_rooms(x, y, z, plan, action):
    office_room = load_pybullet("/home/harry/Coding/MotionPlanning/office/office_large.urdf", scale=0.01)
    set_point(office_room, (x, y, z))

    create_desk_computer_models(x, y - 2, z, plan, action, add_to_collisions=False)


def create_office_perimeter():
    for i in np.arange(-9, 4.5 * 10, 4.5):
        make_office_rooms(-27, i, 0, 0, 0)
        make_office_rooms(27, i, 0, 0, 0)

    for i in np.arange(-27, 27.01, 6):
        make_office_rooms(i, 4.5 * 10, 0, 0, 0)


def create_walls():
    wall_1 = load_pybullet('/home/harry/Coding/MotionPlanning/models/short_wall.urdf')
    set_quat(wall_1, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(wall_1, (-24, 13.5, 0))

    wall_2 = load_pybullet('/home/harry/Coding/MotionPlanning/models/long_wall.urdf')
    set_quat(wall_2, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(wall_2, (-12, 16, 0))

    wall_3 = load_pybullet('/home/harry/Coding/MotionPlanning/models/medium_walls.urdf')
    set_quat(wall_3, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(wall_3, (0, 21, 0))

    wall_4 = load_pybullet('/home/harry/Coding/MotionPlanning/models/long_wall.urdf')
    set_quat(wall_4, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(wall_4, (12, 16, 0))

    wall_5 = load_pybullet('/home/harry/Coding/MotionPlanning/models/short_wall.urdf')
    set_quat(wall_5, quat_from_euler(Euler(yaw=PI / 2)))
    set_point(wall_5, (24, 13.5, 0))

    wall_6 = load_pybullet('/home/harry/Coding/MotionPlanning/models/short_wall.urdf')
    set_point(wall_6, (-2, 41, 0))

    wall_7 = load_pybullet('/home/harry/Coding/MotionPlanning/models/short_wall.urdf')
    set_point(wall_7, (2, 41, 0))

    wall_8 = load_pybullet('/home/harry/Coding/MotionPlanning/models/short_wall.urdf')
    set_point(wall_8, (-2, -13.5, 0))

    wall_9 = load_pybullet('/home/harry/Coding/MotionPlanning/models/short_wall.urdf')
    set_point(wall_9, (2, -13.5, 0))

    for i in range(len(collisions)):
        for j in range(len(collisions[i])):
            collisions[i][j].append(wall_1)
            collisions[i][j].append(wall_2)
            collisions[i][j].append(wall_3)
            collisions[i][j].append(wall_4)
            collisions[i][j].append(wall_5)
            collisions[i][j].append(wall_6)
            collisions[i][j].append(wall_7)


def create_door_way(x, y, z):
    door_way_half = load_pybullet('/home/harry/Coding/MotionPlanning/models/door_way_half.urdf')
    door_way_second_half = load_pybullet('/home/harry/Coding/MotionPlanning/models/door_way_half.urdf')
    door_way_top = load_pybullet('/home/harry/Coding/MotionPlanning/models/door_way_top.urdf')
    set_point(door_way_half, (x - 3.5, y, z))
    set_point(door_way_second_half, (x + 3.5, y, z))
    set_point(door_way_top, (x, y, z + 2.625))

def rotate_point_around_origin(point):
    return np.array([-point[1], point[0], 0])

def main(plan, iteration, use_pr2_drake=True):
    connect(use_gui=True)
    add_data_path()
    set_camera_pose(camera_point=(0, -15, 50), target_point=(0, 0, 30))

    MODEL_DIRECTORY = join_paths(get_parent_dir(__file__), os.pardir, 'models/')
    floor = load_pybullet('models/short_floor.urdf', scale=100)

    # shared space

    create_reception_area(0, 0, 0, 1, 0)
    create_reception_area(-7, 0, 0, 1 , 0)
    create_reception_area(7, 0, 0, 1, 0)

    create_desk_computer_models(-10, 3, 0, 1, 0)
    create_desk_computer_models(-5, 3, 0, 1, 0)
    create_desk_computer_models(-0, 3, 0, 1, 0)
    create_desk_computer_models(5, 3, 0, 1, 0)
    create_desk_computer_models(10, 3, 0, 1, 0)

    create_conference_table(-6, 10, 0, 1, 1)
    create_conference_table(-6, 15, 0, 1, 1)
    create_conference_table(-6, 20, 0, 1, 1)

    create_desk_computer_models(-6, 30, 0, 1, 2)
    create_desk_computer_models(6, 30, 0, 2, 2)

    create_desk_computer_models(2, 10, 0, 2, 1)
    create_desk_computer_models(6, 10, 0, 2, 1)
    create_desk_computer_models(10, 10, 0, 2, 1)

    create_desk_computer_models(2, 15, 0, 2, 1)
    create_desk_computer_models(6, 15, 0, 2, 1)
    create_desk_computer_models(10, 15, 0, 2, 1)

    create_desk_computer_models(2, 20, 0, 2, 1)
    create_desk_computer_models(6, 20, 0, 2, 1)
    create_desk_computer_models(10, 20, 0, 2, 1)

    create_desk_computer_models(14, 0, 0, 3, 0)
    create_desk_computer_models(18, 0, 0, 3, 0)
    create_desk_computer_models(22, 0, 0, 3, 0)

    create_conference_table(16, 3.5, 0, 3, 0)
    create_conference_table(20, 3.5, 0, 3, 0)

    create_desk_computer_models(14, 10, 0, 3, 1)
    create_desk_computer_models(18, 10, 0, 3, 1)
    create_desk_computer_models(22, 10, 0, 3, 1)


    create_desk_computer_models(14, 20, 0, 3, 1)
    create_desk_computer_models(18, 20, 0, 3, 1)
    create_desk_computer_models(22, 20, 0, 3, 1)

    create_conference_table(16, 15, 0, 3, 1)
    create_conference_table(20, 15, 0, 3, 1)

    create_desk_computer_models(18, 30, 0, 3, 2)
    create_desk_computer_models(18, 25, 0, 3, 2)

    create_conference_table(-15.5, 24, 0, 0, 2)
    create_conference_table(-18.5, 24, 0, 0, 2)

    create_conference_table(-17.5, 27.5, 0, 0, 2)
    create_conference_table(-20.5, 27.5, 0, 0, 2)

    create_conference_table(-15.5, 32.5, 0, 0, 2)
    create_conference_table(-18.5, 32.5, 0, 0, 2)

    create_office_perimeter()

    create_door_way(-6, 6.15, 0)
    create_door_way(6, 6.15, 0)
    create_door_way(-18, 6.15, 0)
    create_door_way(18, 6.15, 0)

    create_door_way(-6, 22.15, 0)
    create_door_way(6, 22.15, 0)
    create_door_way(-18, 22.15, 0)
    create_door_way(18, 22.15, 0)

    create_door_way(-6, 36.15, 0)
    create_door_way(6, 36.15, 0)
    create_door_way(-18, 36.15, 0)
    create_door_way(18, 36.15, 0)

    create_door_way(-6, -4, 0)
    create_door_way(6, -4, 0)
    create_door_way(-18, -4, 0)
    create_door_way(18, -4, 0)

    create_walls()
    # table/table.urdf, table_square/table_square.urdf, cube.urdf, block.urdf, door.urdf
    obstacles = collisions

    pr2_urdf = DRAKE_PR2_URDF if use_pr2_drake else PR2_URDF
    with HideOutput():
        pr2 = load_model(pr2_urdf, fixed_base=True)  # TODO: suppress warnings?
    dump_body(pr2)


    z = base_aligned_z(pr2)
    print(z)
    # z = stable_z_on_aabb(pr2, AABB(np.zeros(3), np.zeros(3)))
    print(z)
    set_quat(pr2, quat_from_euler(Euler(yaw=PI/2)))
    # set_point(pr2, Point(x=6, y=22, z=0))
    print(get_aabb(pr2))
    # wait_if_gui()

    plans_x = [
        [[(-18, -3, 0), (-18, 5, 0)], [(-18, 5, 0), (-18, 20, 0)], [(-18, 20, 0), (-18, 37, 0)]],
        [[(0, -3, 0), (0, 5, 0)], [(-6, 5, 0), (-6, 22, 0)], [(-6, 22, 0), (-6, 37, 0)]],
        [[(6, -4, 0), (6, 6, 0)], [(6, 6, 0), (6, 22, 0)], [(6, 22, 0), (6, 37, 0)]],
        [[(18, -3, 0), (18, 6, 0)], [(18, 6, 0), (18, 22, 0)], [(18, 22, 0), (18, 37, 0)]],
    ]

    plans_rect_x = [
        [(-24, -12), (-24, -12), (-24, -12)],
        [(-12, 12), (-12, 0), (-12, 0)],
        [(-12, 12), (0, 12), (0, 12)],
        [(12, 24), (12, 24), (12, 24)],
    ]

    plans_rect_y = [
        [(-3, 5), (5, 20), (20, 37)],
        [(-3, 5), (5, 22), (22, 37)],
        [(-3, 5), (5, 22), (22, 37)],
        [(-3, 6), (6, 22), (22, 37)],
    ]

    base_start = (6, 5, 0)
    base_goal = (6, -4, 0)
    # test_ikfast(pr2)

    left_joints = joints_from_names(pr2, PR2_GROUPS['left_arm'])
    right_joints = joints_from_names(pr2, PR2_GROUPS['right_arm'])
    torso_joints = joints_from_names(pr2, PR2_GROUPS['torso'])
    set_joint_positions(pr2, left_joints, REST_LEFT_ARM)
    set_joint_positions(pr2, right_joints, rightarm_from_leftarm(REST_LEFT_ARM))
    set_joint_positions(pr2, torso_joints, [0.2])

    arm = 'left'
    other_arm = 'right'
    initial_conf = get_carry_conf(arm, 'side')
    set_arm_conf(pr2, arm, initial_conf)
    open_arm(pr2, arm)
    set_arm_conf(pr2, other_arm, arm_conf(other_arm, REST_LEFT_ARM))
    close_arm(pr2, other_arm)

    # add_line(base_start, base_goal, color=RED)

    if use_pr2_drake:
        paths = []
        for i in range(len(plans_x[2])):
            path = test_base_motion(pr2, plans_x[2][i][0], plans_x[2][i][1], obstacles=obstacles[2][i])
                                        # rect_1=[plans_rect_x[2][i]], rect_2=[plans_rect_y[2][i]], plan_id=2,
                                        # action_id=i, iteration_id=iteration)
            paths.append(path)
        cur_actions = ['base', 'base', 'base']
        cur_attachments = [None, None, None]

        record_plan(pr2, cur_actions, paths, cur_attachments, f'plan_{plan}.mp4')

    disconnect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Description of your script")
    parser.add_argument("--plan", type=int, help="An integer parameter")
    parser.add_argument("--iteration", type=int, help="An integer parameter")
    args = parser.parse_args()

    main(args.plan, args.iteration)

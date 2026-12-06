"""
This is a starter script of the controller for "Mapping and Navigation with BTs" lab of CSCA 5342 Module 3.

If the configuration space map doesn't yet exist, the robot will first circle clockwise
and counterclockwise around the table to recognise and map obstacles. As soon as the mapping is done it
advances to planning and navigation stages to reach points (-1.46, -3.12) and (0.88, 0.09).

In planning it runs a simple RRT algorithm to find a path (array of [x,y] waypoints). In navigation it
runs a simple P-controller with angular velocity clipping tweaks.

If you want to alter something to observe changes I would suggest starting with tweaking these constants
in planning.py

        P = 0.1
        DELTA = 50.0

Or placing the robot at any different starting position.
Or changing the seed value in np.random.seed(42) before the main loop

This picture should give you some ideas of what to expect if everything succeeds, nothing crashes
https://github.com/NKolotey/CUBoulder/blob/main/projects/webots/csca5342w3.png
"""

from os.path import exists

import numpy as np
import py_trees
from py_trees.composites import Sequence, Parallel, Selector

from mapping import Mapping
from navigation import Navigation
from planning import Planning

# You may need to import some classes of the controller module. Ex:
#  from controller import Robot, Motor, DistanceSensor
from controller import Supervisor

# Create the Robot instance.
robot = Supervisor()

# Get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

# Here I'm initializing some objects, in the behavior classes I'm expecting them
# all to be already initialised. Although there is no need to save them into
# blackboard dictionary since they can all be accessed via the robot instance

# Actuators
motor_left = robot.getDevice('wheel_left_joint')
motor_right = robot.getDevice('wheel_right_joint')

motor_left.setPosition(float('inf'))
motor_right.setPosition(float('inf'))
motor_left.setVelocity(0.0)
motor_right.setVelocity(0.0)

# Sensors
gps = robot.getDevice('gps')
gps.enable(timestep)

compass = robot.getDevice('compass')
compass.enable(timestep)

lidar = robot.getDevice('Hokuyo URG-04LX-UG01')
lidar.enable(timestep)
lidar.enablePointCloud()

# Make the orange invisible to the lidar
lidar_node = robot.getFromDef("lidar")
marker_node = robot.getFromDef("marker")
marker_node.setVisibility(lidar_node, False)

# Waypoints
WP = [
    [0.2, 0.2], [0.6, 0.0], [0.6,-1.5], [0.6, -3.0], [-0.6, -3.4],
    [-1.7,-3.0], [-1.7,-1.5], [-1.7, 0.1], [-0.6, 0.4]]

# Add the backward sequence
WP += WP[-2::-1]

# Probabilistic world map stores floating point values between 0.0 and 1.0
# meaning probability that a particular cell contains an obstacle. 
# as soon as something is observed at a particular location, probability of the
# corresponding cell is changed as
#
#     stored_value = 0.99 * stored_value + 0.01 * new_value
#
# this effectively lets the observations gradually saturate over time,
# but still stay in the range [0..1]. For this lab I don't implement Bresenham
# line algorithm to wipe pixels along the view ray, so the new_value is always 1
# and probabilities are only increasing.
world_map = np.zeros((200, 300))
 
def world2map(xw, yw):
    p = np.asarray([xw + 2.35, 1.9 - yw]) * 50
    p = np.clip(p, 0, [199, 299]).astype(int)
    return p

def map2world(xm, ym):
    p = np.asarray([xm / 50 - 2.35, 1.9 - ym / 50])
    return p


class DoesMapExist(py_trees.behaviour.Behaviour):
    def update(self):
        file_exists = exists('cspace.npy')
        if file_exists:
            print("Map already exists")
            return py_trees.common.Status.SUCCESS
        else:
            print("Map does not exist")
            return py_trees.common.Status.FAILURE


class Blackboard:
    def __init__(self):
        self.data = {}

    def write(self, key, value):
        self.data[key] = value

    def read(self, key):
        return self.data.get(key)

blackboard = Blackboard()
blackboard.write('robot', robot)
blackboard.write('waypoints', np.array(WP))
blackboard.write('world_map', world_map)
blackboard.write('world2map', world2map)
blackboard.write('map2world', map2world)

tree = Sequence("Main", memory=True, children=[
    Selector("Does map exist?", memory=True, children=[
        DoesMapExist("Test for map"),
        Parallel("Mapping", policy=py_trees.common.ParallelPolicy.SuccessOnOne(), children=[
            Mapping("map the environment", blackboard),
            Navigation("move around the table", blackboard)
        ]),
    ]),
    Planning("compute path to lower left corner", blackboard, (-1.46, -3.12)),
    Navigation("move to lower left corner", blackboard),
    Planning("compute path to sink", blackboard, (0.88, 0.09)),
    Navigation("move to sink", blackboard)
])
tree.setup_with_descendants()

# Make numpy randomness reproducible
np.random.seed(42)

# Main loop:
# - perform simulation steps until Webots is stopping the controller
while robot.step(timestep) != -1:
    if tree.status not in (py_trees.common.Status.SUCCESS, py_trees.common.Status.FAILURE):
        tree.tick_once()

# Enter here exit cleanup code.


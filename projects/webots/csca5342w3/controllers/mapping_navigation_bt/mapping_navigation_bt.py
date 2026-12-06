"""mapping_navigation_bt controller."""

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
# all to be already initilized. Although there is no need to save them into
# blackboard dictionary since thy all can accessed via the robot instance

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
# meaning the probability of a particular point to be have an obstacle. 
# as soon as something is observed at a potricular location, probability of the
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
            print("Map doens not exist")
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
    Planning("compute patch to sink", blackboard, (0.88, 0.09)),
    Navigation("move to sink", blackboard)
])
tree.setup_with_descendants()

# To make everything reproducible
np.random.seed(42)

# Main loop:
# - perform simulation steps until Webots is stopping the controller
while robot.step(timestep) != -1:
    if tree.status not in (py_trees.common.Status.SUCCESS, py_trees.common.Status.FAILURE):
        tree.tick_once()

# Enter here exit cleanup code.


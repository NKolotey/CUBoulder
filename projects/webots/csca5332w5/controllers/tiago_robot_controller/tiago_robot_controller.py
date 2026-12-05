"""
## DISCLAIMER

The simulation is sometimes unstable on my laptop with Webots R2025a.
The robot may break apart without an obvious cause. I have also noticed
different behavior after a fresh reboot compared with longer computer uptime.

Webots often prints this warning:
WARNING: The current physics step could not be computed correctly. Your world
may be too complex. If this problem persists, try simplifying your bounding
object(s), reducing the number of joints, or reducing WorldInfo.basicTimeStep.

I cannot use a smaller basicTimeStep because the simulation becomes too slow.
I have not figured out why it is so slow; CPU resources seem sufficient.

If the robot breaks apart, please reset the simulation and retry at least once.

For the configuration space, I needed different convolution kernel sizes
at different basicTimeStep settings to meet the requirement for a
"one-pixel wide path (in narrow areas)". If your resulting map differs,
then the kernel size may need further adjustment.

A PNG showing the result on my computer is available here:
https://github.com/NKolotey/CUBoulder/blob/main/projects/webots/csca5332w5.png

Suggestions for improving simulation stability are welcome.
"""

from controller import Supervisor
import numpy as np
from matplotlib import pyplot as plt
from scipy import signal

# Create the Robot instance.
robot = Supervisor()

# Get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

# Actuators
motor_left = robot.getDevice('wheel_left_joint')
motor_right = robot.getDevice('wheel_right_joint')

motor_left.setPosition(float('inf'))
motor_right.setPosition(float('inf'))
motor_left.setVelocity(0.0)
motor_right.setVelocity(0.0)

# Speed limits (likely equal)
MAX_SPEED_L = motor_left.getMaxVelocity()
MAX_SPEED_R = motor_right.getMaxVelocity()

# Sensors
gps = robot.getDevice('gps')
gps.enable(timestep)

compass = robot.getDevice('compass')
compass.enable(timestep)

lidar = robot.getDevice('Hokuyo URG-04LX-UG01')
lidar.enable(timestep)
lidar.enablePointCloud()

lidar_angles = np.linspace(
    lidar.getFov()/2, -lidar.getFov()/2,
    lidar.getHorizontalResolution())

# Display
display = robot.getDevice('display')

# Get the reference to the orange location
marker_node = robot.getFromDef("marker")
marker = marker_node.getField("translation")

# Make the orange invisible to the lidar
lidar_node = robot.getFromDef("lidar")
marker_node.setVisibility(lidar_node, False)

# Waypoints
WP = [
    [0.2, 0.2], [0.6, 0.0], [0.6,-1.5], [0.6, -3.0], [-0.6, -3.4],
    [-1.7,-3.0], [-1.7,-1.5], [-1.7, 0.1], [-0.6, 0.4]]
index = 0
index_dir = 1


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


# Main loop:
# - perform simulation steps until Webots is stopping the controller
while robot.step(timestep) != -1:
    
    # x, y of the slot (in world coordingates)
    xws, yws = gps.getValues()[:2]
    theta = np.arctan2(*compass.getValues()[:2])
    
    # x, y of the robot (in world coordingates)
    xwr = xws - 0.203*np.cos(theta)
    ywr = yws - 0.203*np.sin(theta)
    
    # Mark the trajectory
    px, py = world2map(xwr, ywr)
    display.setColor(0xFF0000)
    display.drawPixel(px, py)

    # Get lidar range image and drop the first and last 80 readings
    lidar_ranges = np.array(lidar.getRangeImage())
    ranges = lidar_ranges[80:-80]
    angles = lidar_angles[80:-80]
    ranges[ranges == np.inf] = 100
    
    # Translation matrix
    w_T_r = np.array([
        [np.cos(theta), -np.sin(theta), xws],
        [np.sin(theta), np.cos(theta),  yws],
        [0, 0, 1]
    ])

    X_i = np.array([
        ranges * np.cos(angles), 
        ranges * np.sin(angles), 
        np.ones(len(angles))])
    
    D = w_T_r @ X_i
    
    # Update probabilities and visualize
    X, Y = D[0,:], D[1,:]
    for i in range(D.shape[1]):
        px, py = world2map(X[i], Y[i])
        world_map[px, py] = 0.99 * world_map[px, py] + 0.01
        
        v = int(world_map[px, py] * 255)
        v = v if v <= 255 else 255
        color = v*256**2 + v*256 + v
        
        display.setColor(color)
        display.drawPixel(px, py)
    
    # rho is the distance to the next waypoint
    # alpha is the remainin angle to turn
    rho = np.sqrt((xwr - WP[index][0])**2 + (ywr - WP[index][1])**2)
    alpha = np.arctan2(WP[index][1] - ywr, WP[index][0] - xwr) - theta

    # Ensure alpha in in [-pi..pi] range
    if alpha > np.pi:
        alpha -= 2*np.pi
        
    if alpha < -np.pi:
        alpha += 2*np.pi

    # If the waypoint already very close
    if rho < 0.3:
        index += index_dir
        if index >= len(WP):
            index_dir = -1
            index = len(WP) - 1
            
        if index < 0:
            break
            
        else:
            marker.setSFVec3f([*WP[index], 0.05])
            marker_node.resetPhysics()
    
    # A simple P-controller
    p1, p2 = 6, 4
    leftwheel = -p1*alpha + p2*rho
    rightwheel = p1*alpha + p2*rho
        
    leftwheel = np.clip(leftwheel, -MAX_SPEED_L, MAX_SPEED_L)
    rightwheel = np.clip(rightwheel, -MAX_SPEED_R, MAX_SPEED_R)
    
    motor_left.setVelocity(leftwheel)
    motor_right.setVelocity(rightwheel)


# Out of the main loop, stop moving 
motor_left.setVelocity(0)
motor_right.setVelocity(0)

# This kernel size depends on the world/environment settings
kernel = np.ones((33, 33))
cmap = signal.convolve2d(world_map, kernel, mode='same')

cspace = cmap > 0.9
h, w = cspace.shape

# Show the map
fig, ax = plt.subplots(figsize=(9, 6))
ax.imshow(cspace, interpolation='nearest', vmin=0, vmax=1)

# Since I received a negative feedback for not clearly proving that the nawrrow
# passage is exactly 1 pixel wide, I'm adding these grid. Please maximize the
# window and zoom at a particular area to see the individual pixels if you have
# any doubts.

ax.set_xticks(np.arange(-0.5, w, 1), minor=True)
ax.set_yticks(np.arange(-0.5, h, 1), minor=True)
ax.grid(which='minor', color='gray', linewidth=0.1)
ax.tick_params(which='minor', bottom=False, left=False)

plt.show()

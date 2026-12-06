import py_trees
import numpy as np
from scipy import signal

class Mapping(py_trees.behaviour.Behaviour):
    def __init__(self, name, blackboard):
        super(Mapping, self).__init__(name)
        self.blackboard = blackboard

    def setup(self):
        self.robot = self.blackboard.read('robot')
        self.gps = self.robot.getDevice('gps')
        self.compass = self.robot.getDevice('compass')
        self.lidar = self.robot.getDevice('Hokuyo URG-04LX-UG01')
        self.display = self.robot.getDevice('display')
        
        self.lidar_angles = np.linspace(
            self.lidar.getFov()/2, -self.lidar.getFov()/2,
            self.lidar.getHorizontalResolution())

        self.world_map = self.blackboard.read('world_map')
        self.world2map = self.blackboard.read('world2map')

    def initialise(self):
        print("Mapping initialised")

    def update(self):
        self.hasrun = True

        # x, y of the robot (in world coordinates)
        xwr, ywr = self.gps.getValues()[:2]
        theta = np.arctan2(*self.compass.getValues()[:2])

        # x, y of the lidar slot (in world coordinates)
        xws = xwr + 0.203*np.cos(theta)
        yws = ywr + 0.203*np.sin(theta)

        # Get lidar range image and drop the first and last 80 readings
        lidar_ranges = np.array(self.lidar.getRangeImage())
        ranges = lidar_ranges[80:-80]
        angles = self.lidar_angles[80:-80]
        ranges[ranges == np.inf] = 100

        # Transformation matrix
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
            px, py = self.world2map(X[i], Y[i])
            self.world_map[px, py] = 0.99 * self.world_map[px, py] + 0.01
            
            v = int(self.world_map[px, py] * 255)
            v = v if v <= 255 else 255
            color = v*256**2 + v*256 + v
            
            self.display.setColor(color)
            self.display.drawPixel(px, py)

        return py_trees.common.Status.RUNNING
    
        
    def terminate(self, new_status):
        if self.hasrun:
            kernel = np.ones((33, 33))
            cmap = signal.convolve2d(self.world_map, kernel, mode='same')
            cspace = cmap > 0.9
            np.save('cspace', cspace)

            print("Saved map as cspace.npy")

    
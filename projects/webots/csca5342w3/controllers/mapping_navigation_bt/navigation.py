import py_trees
import numpy as np

class Navigation(py_trees.behaviour.Behaviour):
    
    def __init__(self, name, blackboard):
        super(Navigation, self).__init__(name)
        self.blackboard = blackboard

    def setup(self):
        self.robot = self.blackboard.read('robot')
        self.gps = self.robot.getDevice('gps')
        self.compass = self.robot.getDevice('compass')
        self.marker_node = self.robot.getFromDef("marker")
        self.marker = self.marker_node.getField("translation")
        self.motor_left = self.robot.getDevice('wheel_left_joint')
        self.motor_right = self.robot.getDevice('wheel_right_joint')
        self.display = self.robot.getDevice('display')
        self.world2map = self.blackboard.read('world2map')

        self.MAX_SPEED_L = self.motor_left.getMaxVelocity()
        self.MAX_SPEED_R = self.motor_right.getMaxVelocity()


    def initialise(self):
        self.WP = self.blackboard.read('waypoints')
        self.index = 0

        print(f"Navigation is initialised, {len(self.WP)} waypoints to visit")

    def update(self):
        # x, y of the robot (in world coordinates)
        xwr, ywr = self.gps.getValues()[:2]
        theta = np.arctan2(*self.compass.getValues()[:2])

        # Mark the trajectory
        px, py = self.world2map(xwr, ywr)
        self.display.setColor(0xFF0000)
        self.display.drawPixel(px, py)

        # rho is the distance to the next waypoint
        # alpha is the remaining angle to turn
        rho = np.sqrt((xwr - self.WP[self.index][0])**2 + (ywr - self.WP[self.index][1])**2)
        alpha = np.arctan2(self.WP[self.index][1] - ywr, self.WP[self.index][0] - xwr) - theta

        # Ensure alpha is in [-pi..pi] range
        if alpha > np.pi:
            alpha -= 2*np.pi
            
        if alpha < -np.pi:
            alpha += 2*np.pi

        # If the waypoint is already very close
        if rho < 0.3:
            self.index += 1

            if self.index >= len(self.WP):
                print("The final point is reached, navigation is over")
                return py_trees.common.Status.SUCCESS
                
            else:
                self.marker.setSFVec3f([*self.WP[self.index], 0.05])
                self.marker_node.resetPhysics()

        # A simple P-controller
        p1, p2 = 6, 4
        leftwheel = -p1*alpha + p2*rho
        rightwheel = p1*alpha + p2*rho

        leftwheel = np.clip(leftwheel, -self.MAX_SPEED_L, self.MAX_SPEED_L)
        rightwheel = np.clip(rightwheel, -self.MAX_SPEED_R, self.MAX_SPEED_R)
        
        # Suppress aggressive spinning
        difference = abs(leftwheel - rightwheel)
        threshold = (self.MAX_SPEED_L + self.MAX_SPEED_R)/2        
        if difference > threshold:
            scale = threshold / difference
            leftwheel *= scale
            rightwheel *= scale        

        self.motor_left.setVelocity(leftwheel)
        self.motor_right.setVelocity(rightwheel)

        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        print("Navigation is terminated, stopping")
        self.motor_left.setVelocity(0)
        self.motor_right.setVelocity(0)

import py_trees
import numpy as np
from math import dist
from supercover import line_is_free

class Planning(py_trees.behaviour.Behaviour):
    def __init__(self, name, blackboard, destination):
        super(Planning, self).__init__(name)
        self.blackboard = blackboard
        self.destination = destination        

    def setup(self):        
        self.robot = self.blackboard.read('robot')
        self.gps = self.robot.getDevice('gps')
        self.display = self.robot.getDevice('display')
        self.world2map = self.blackboard.read('world2map')
        self.map2world = self.blackboard.read('map2world')

    def initialise(self):
        self.cspace = np.load('cspace.npy')
        print("Planning is initialised, map is loaded")

    def update(self):
        # x, y of the robot (in world coordinates)
        xwr, ywr = self.gps.getValues()[:2]

        origin = self.world2map(xwr, ywr)
        q_goal = self.world2map(*self.destination)

        P = 0.1
        DELTA = 50.0
        MAX_NODES = 1000

        G = {}
        G[tuple(origin)] = None

        # This is a simple RRT implementation with no enhancements like smoothing or whatever.
        # As soon as the goal is reached it just back-tracks the path to the root (origin).
        #
        # I STRONGLY DISAGREE with this sentence in "Introduction to RRT" reading (Module 2):
        #
        # >  While RRT can construct a graph without relying on a grid map, finding the shortest
        # >  path in the RRT graph still requires a path planning algorithm such as Dijkstra or A*.
        # >  These algorithms use the graph constructed by the RRT to find the shortest path
        # >  between the start and goal configurations, taking into account any constraints or
        # >  obstacles in the environment.
        #
        # RRT is a tree rooted at the source node and having the destination node as a leaf.
        # There is no meaningful reason to run Dijkstra or A* over the TREE structure - it won't
        # find any OTHER shorter path just because there is only ONE path connecting any two points.

        while tuple(q_goal) not in G:

            if (len(G) > MAX_NODES):
                print(f"Couldn't find any route connecting {origin} to {q_goal} after probing {len(G)} nodes")
                return py_trees.common.Status.FAILURE

            q_rand = q_goal if np.random.random() < P else np.random.randint(self.cspace.shape)

            # Finds the closest node q_near and makes q_new no farther than DELTA from it
            q_near = min(G, key=lambda q: dist(q, q_rand))
            d = dist(q_near, q_rand)
            scale = DELTA / max(DELTA, d)
            q_new = q_near + ((q_rand - q_near) * scale).astype(int)

            # If already in the graph
            if tuple(q_new) in G:
                continue

            # If obstacles
            if not line_is_free(self.cspace, q_new, q_near):
                continue

            G[tuple(q_new)] = tuple(q_near)


        # Display all the edges of the RRT in gray
        self.display.setColor(0x404040)
        for node, parent in G.items():
            if parent is not None:
                self.display.drawLine(node[0], node[1], parent[0], parent[1])

        # Backtrack from the goal to the origin
        q = tuple(q_goal)
        root = tuple(origin)
        path = [q]

        while q != root:
            q = G[q]
            path.append(q)

        # The planned route in blue
        self.display.setColor(0x0000FF)
        for (x1, y1), (x2, y2) in zip(path, path[1:]):
            self.display.drawLine(x1, y1, x2, y2)

        # Make a new waypoints array
        waypoints = np.array([self.map2world(*point) for point in reversed(path)])
        self.blackboard.write('waypoints', waypoints)

        print(f"Planning succeeded, found a path of {len(waypoints)} waypoints")
        return py_trees.common.Status.SUCCESS

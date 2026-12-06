"""
Conservative supercover line-of-sight check for a 2D occupancy grid.

Python implementation generated with assistance from OpenAI ChatGPT.
Includes bounds checking and treats corner-touching cells as intersected.

Algorithm reference:
Red Blob Games, "Line drawing on a grid", sections 2.2 and 2.3.
https://www.redblobgames.com/grids/line-drawing/
"""

def line_is_free(obstacles, p1, p2):
    i, j = map(int, p1)
    i1, j1 = map(int, p2)

    di, dj = abs(i1 - i), abs(j1 - j)
    si = (i1 > i) - (i1 < i)
    sj = (j1 > j) - (j1 < j)
    rows, cols = obstacles.shape

    def free(a, b):
        return (
            0 <= a < rows
            and 0 <= b < cols
            and not obstacles[a, b]
        )

    if not free(i, j):
        return False

    ni = nj = 0

    while ni < di or nj < dj:
        decision = (2 * ni + 1) * dj - (2 * nj + 1) * di

        if decision == 0:
            # Crossing a corner: check both adjacent cells.
            if not free(i + si, j) or not free(i, j + sj):
                return False
            i += si
            j += sj
            ni += 1
            nj += 1
        elif decision < 0:
            i += si
            ni += 1
        else:
            j += sj
            nj += 1

        if not free(i, j):
            return False

    return True

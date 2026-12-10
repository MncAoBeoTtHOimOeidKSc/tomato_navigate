"""Resolve Navigate intent using measured observations and local site config."""
import math

import numpy as np

from direct_base import MAX_MOVE_M
from geometry import alignment_delta
from search_geometry import approach
from skill_runtime import Reject

XY_TOL_M = .05
Z_TOL_M = .05


def align_plan(point, reference):
    error = np.asarray(point) - reference
    if abs(error[2]) > Z_TOL_M:
        raise Reject('TARGET_HEIGHT_DIFFERS_FROM_REFERENCE')
    if np.linalg.norm(error[:2]) <= XY_TOL_M:
        return 0., 0.
    distance, turn = alignment_delta(point, reference)
    if abs(distance) > MAX_MOVE_M:
        raise Reject('CORRECTION_TOO_LARGE')
    return distance, turn


def free_cell(grid, pose):
    origin = grid.info.origin
    q = origin.orientation
    if max(abs(q.x), abs(q.y), abs(q.z)) > 1e-6 or abs(abs(q.w)-1) > 1e-6:
        raise Reject('UNSUPPORTED_ROTATED_MAP_ORIGIN')
    x = math.floor((pose[0]-origin.position.x) / grid.info.resolution)
    y = math.floor((pose[1]-origin.position.y) / grid.info.resolution)
    return 0 <= x < grid.info.width and 0 <= y < grid.info.height and grid.data[y*grid.info.width+x] == 0


def map_goal(args, obs, current_pose, signature, grid, cfg, standoff):
    if obs is not None and (obs.get('map_id') != cfg['map_id'] or obs.get('map_signature') != signature or
                            'map_pose' not in obs):
        raise Reject('OBSERVATION_MAP_UNAVAILABLE_OR_CHANGED')
    if args.get('goal') == 'approach':
        pose = approach(current_pose, obs['positions']['map']['xyz_m'], standoff)
        if pose is None:
            return None
    else:
        pose = args['target_pose']
    if not free_cell(grid, pose):
        raise Reject('NAVIGATION_TARGET_CELL_NOT_FREE')
    return list(pose)

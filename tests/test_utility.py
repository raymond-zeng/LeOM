import numpy as np
from scripts.utility_report import physical
from scripts.tworoom_pilot import UTILITY


def test_door_detour_and_timeout_window():
    # Vertical wall at x=10, door at y=4 admitting y=3..5.
    geometry = np.array([[20,1,10,1,2,1,1,4,0]] * 2)
    xy = np.array([[[6,10],[6,10]], [[6,5],[6,5]], [[14,5],[14,5]]])
    goal = np.array([[14,10]] * 2)
    gain, crossing, projected = physical(xy,goal,geometry,np.array([1,2]))
    np.testing.assert_array_equal(gain, [5,13])
    np.testing.assert_array_equal(crossing, [False,True])
    assert projected == 0
    # Horizontal walls use the other axis.
    geometry[:,3] = 0
    swapped = physical(xy[:,:,::-1],goal[:,::-1],geometry,np.array([1,2]))
    np.testing.assert_array_equal(swapped[0],gain)
    np.testing.assert_array_equal(swapped[1],crossing)


def test_shared_continuation_has_closed_loop_control():
    assert len(set(UTILITY)) == len(UTILITY) == 16
    for name in UTILITY:
        if name.startswith('shared_'):
            assert name[7:] in UTILITY

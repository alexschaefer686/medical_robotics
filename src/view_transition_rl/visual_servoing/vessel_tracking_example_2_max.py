#!/usr/bin/env python
"""Mask-based hill climbing to the longitudinal view with the largest vessel area.

Every ``~command_period_sec`` the node sends at most one relative probe motion
(geometry_msgs/Twist in the probe frame) on ``~action_topic``, in two phases:

1. centre: move along probe x until the vessel centroid is within ``~deadband_px`` of the
   image centre (needs at least ``~min_vessel_pixels`` vessel pixels).
2. refine: hill-climb the vessel area (pixels), cycling through rotation about probe z
   (``~yaw_step_deg``, first towards ``~angular_direction``), probe y translation
   (``~y_step_m``) and rotation about probe x (``~roll_step_deg``). Each round steps one of
   them in its last successful direction and keeps going while the area grows by more than
   ``~min_area_gain`` (relative). If the first step does not help, it tries the other side.
   If neither side helps, it goes back and halves the step. It stops when all steps are
   below their minimum (``~min_yaw_step_deg``, ``~min_y_step_m``, ``~min_roll_step_deg``),
   or at the start of a round after ``~max_refine_steps`` commands, and then holds.

The z rotation takes the probe from the transverse to the longitudinal view. Near the
transverse view the area hardly changes with the angle, so ``~yaw_step_deg`` must be large
enough for one step to change the area by more than ``~min_area_gain``.

The node starts as soon as it receives a valid mask.
"""

from __future__ import division, print_function

import math
import threading

import numpy as np
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image

# Refined one after another: rotation about probe z, probe y translation, rotation about probe x.
REFINE_AXES = ("yaw", "y", "roll")


def mask_from_msg(msg):
    """Convert a mono8 Image to a 2-D array while honouring row padding."""
    if msg.height <= 0 or msg.width <= 0 or msg.step < msg.width:
        raise ValueError("invalid image dimensions or row stride")
    required = int(msg.height) * int(msg.step)
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if data.size < required:
        raise ValueError("image data is shorter than height * step")
    return data[:required].reshape(int(msg.height), int(msg.step))[:, :int(msg.width)]


def vessel_measurements(mask):
    """Return vessel pixel count, horizontal centroid, and bounding-box width ratio."""
    _rows, cols = np.nonzero(np.asarray(mask) != 0)
    if cols.size == 0:
        return 0, None, 0.0
    bounding_width = int(cols.max()) - int(cols.min()) + 1
    return int(cols.size), float(cols.mean()), float(bounding_width) / float(mask.shape[1])

class VesselTrackingExample(object):
    def __init__(self):
        self.mask_topic = rospy.get_param('~mask_topic', '/vessel_segmentation_node/vessel_mask')
        self.action_topic = rospy.get_param('~action_topic', '/probe_action')

        self.gain_m_per_px = float(rospy.get_param('~gain_m_per_px', 0.0000833333))
        self.direction_sign = float(rospy.get_param('~direction_sign', -1.0))
        self.max_step_m = float(rospy.get_param('~max_step_m', 0.005))
        self.deadband_px = float(rospy.get_param('~deadband_px', 10.0))
        self.min_vessel_pixels = int(rospy.get_param('~min_vessel_pixels', 50))
        self.command_period_sec = float(rospy.get_param('~command_period_sec', 4.0))
        self.mask_timeout_sec = float(rospy.get_param('~mask_timeout_sec', 1.0))

        self.angular_direction = float(rospy.get_param('~angular_direction', 1.0))
        self.initial_step = {'yaw': math.radians(float(rospy.get_param('~yaw_step_deg', 15.0))),
                             'y': float(rospy.get_param('~y_step_m', 0.001)),
                             'roll': math.radians(float(rospy.get_param('~roll_step_deg', 2.0)))}
        self.min_step = {'yaw': math.radians(float(rospy.get_param('~min_yaw_step_deg', 0.25))),
                         'y': float(rospy.get_param('~min_y_step_m', 0.0002)),
                         'roll': math.radians(float(rospy.get_param('~min_roll_step_deg', 0.25)))}
        self.min_area_gain = float(rospy.get_param('~min_area_gain', 0.01))
        self.max_refine_steps = int(rospy.get_param('~max_refine_steps', 100))

        self._validate_parameters()

        self.phase = 'centre'      # centre -> refine -> done
        self.step = dict(self.initial_step)  # current refine step per axis
        self.direction = {'yaw': self.angular_direction, 'y': 1.0, 'roll': 1.0}  # last successful direction
        self.axis = 0              # index into REFINE_AXES of the axis being refined
        self.trial = None          # last refine move: 'forward', 'opposite', 'back', or None at the start
        self.gained = False        # whether the current round has improved the area
        self.best_area = None      # area at the best refine point so far
        self.refine_steps = 0

        self._lock = threading.Lock()
        self._latest_mask = None
        self._mask_time = None

        self.action_pub = rospy.Publisher(self.action_topic, Twist, queue_size=1)
        rospy.Subscriber(self.mask_topic, Image, self._on_mask, queue_size=1)
        rospy.Timer(rospy.Duration(self.command_period_sec), self._on_timer)

        rospy.loginfo(
            "vessel_tracking_example_2: %s -> %s every %.1fs; hill climbing from yaw %.2f deg "
            "(direction %+.0f), y %.2f mm, roll %.2f deg; min area gain %.1f %%",
            self.mask_topic, self.action_topic, self.command_period_sec,
            math.degrees(self.initial_step['yaw']), self.angular_direction, 1000.0 * self.initial_step['y'],
            math.degrees(self.initial_step['roll']), 100.0 * self.min_area_gain)

    def _validate_parameters(self):
        positive = {
            'gain_m_per_px': self.gain_m_per_px,
            'max_step_m': self.max_step_m,
            'deadband_px': self.deadband_px,
            'command_period_sec': self.command_period_sec,
            'mask_timeout_sec': self.mask_timeout_sec,
            'yaw_step_deg': self.initial_step['yaw'],
            'y_step_m': self.initial_step['y'],
            'roll_step_deg': self.initial_step['roll'],
            'min_yaw_step_deg': self.min_step['yaw'],
            'min_y_step_m': self.min_step['y'],
            'min_roll_step_deg': self.min_step['roll'],
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError("~%s must be finite and positive" % name)
        if self.direction_sign not in (-1.0, 1.0):
            raise ValueError("~direction_sign must be -1 or +1")
        if self.angular_direction not in (-1.0, 1.0):
            raise ValueError("~angular_direction must be -1 or +1")
        if self.min_vessel_pixels <= 0:
            raise ValueError("~min_vessel_pixels must be positive")
        for axis in REFINE_AXES:
            if self.min_step[axis] > self.initial_step[axis]:
                raise ValueError("the minimum %s step must not exceed the initial one" % axis)
        if self.min_area_gain < 0.0:
            raise ValueError("~min_area_gain must not be negative")
        if self.max_refine_steps <= 0:
            raise ValueError("~max_refine_steps must be positive")

    def _on_mask(self, msg):
        with self._lock:
            self._latest_mask = msg
            self._mask_time = rospy.get_time()

    def _current_mask(self):
        """The latest mask as an array, or None (logged) if there is no usable one."""
        now = rospy.get_time()
        with self._lock:
            mask_msg = self._latest_mask
            mask_time = self._mask_time

        if mask_msg is None or mask_time is None:
            rospy.logwarn_throttle(10.0, "vessel_tracking_example_2: no mask received; holding")
            return None
        if now - mask_time > self.mask_timeout_sec:
            rospy.logwarn_throttle(5.0, "vessel_tracking_example_2: latest mask is stale; holding")
            return None
        if mask_msg.encoding not in ('mono8', '8UC1'):
            rospy.logwarn_throttle(
                10.0, "vessel_tracking_example_2: expected mono8/8UC1, got %s; holding",
                mask_msg.encoding)
            return None
        try:
            return mask_from_msg(mask_msg)
        except (TypeError, ValueError) as error:
            rospy.logwarn_throttle(10.0, "vessel_tracking_example_2: malformed mask (%s); holding", error)
            return None

    def _on_timer(self, _event):
        mask = self._current_mask()
        if mask is None:
            return
        area, centroid_x, _width_ratio = vessel_measurements(mask)

        if self.phase == 'centre':
            if area < self.min_vessel_pixels:
                rospy.logwarn_throttle(
                    5.0, "vessel_tracking_example_2: vessel not visible enough (%d px); holding", area)
                return
            offset_px = centroid_x - mask.shape[1] / 2.0
            if abs(offset_px) >= self.deadband_px:
                step_m = self.direction_sign * self.gain_m_per_px * offset_px
                #step_m = max(-self.max_step_m, min(self.max_step_m, step_m))
                self._publish(linear_x=step_m)
                rospy.loginfo(
                    "vessel_tracking_example_2: centring offset=%+.1f px -> linear.x=%+.5f m",
                    offset_px, step_m)
                return
            self.phase = 'refine'
            rospy.loginfo("vessel_tracking_example_2: centred (offset %+.1f px, area %d px); hill climbing",
                          offset_px, area)

        if self.phase == 'refine':
            self._refine(area)
            return

        rospy.loginfo_throttle(30.0, "vessel_tracking_example_2: done, area %d px; holding", area)

    def _refine(self, area):
        """One hill-climbing command; area: vessel pixels seen after the previous refine command."""
        axis = REFINE_AXES[self.axis]
        step, direction = self.step[axis], self.direction[axis]
        better = self.best_area is not None and area > self.best_area * (1.0 + self.min_area_gain)

        if self.trial == 'forward':  # now at best + direction * step
            if better:  # keep climbing
                self.best_area, self.gained = area, True
                return self._refine_move(axis, direction * step, 'forward', area)
            if self.gained:  # climbed, then went past the maximum: back to the best, next axis
                return self._refine_move(axis, -direction * step, 'back', area)
            self.direction[axis] = -direction  # the first step did not help: try the other side
            return self._refine_move(axis, -2.0 * direction * step, 'opposite', area)

        if self.trial == 'opposite':  # now at best + direction * step, direction already flipped
            if better:
                self.best_area, self.gained = area, True
                return self._refine_move(axis, direction * step, 'forward', area)
            self.step[axis] = step / 2.0  # neither side is better: back to the best, smaller step
            return self._refine_move(axis, -direction * step, 'back', area)

        # At the best point (after 'back', or at the start): re-measure it, then start a round on
        # the next axis whose step is still above its minimum.
        self.best_area = area
        if self.trial == 'back':
            self.axis = (self.axis + 1) % len(REFINE_AXES)
        if self.refine_steps >= self.max_refine_steps:
            return self._finish("%d refine commands reached" % self.refine_steps, area)
        for _ in REFINE_AXES:
            axis = REFINE_AXES[self.axis]
            if self.step[axis] >= self.min_step[axis]:
                break
            self.axis = (self.axis + 1) % len(REFINE_AXES)
        else:
            return self._finish("converged", area)
        self.gained = False
        return self._refine_move(axis, self.direction[axis] * self.step[axis], 'forward', area)

    def _refine_move(self, axis, amount, trial, area):
        self.trial = trial
        self.refine_steps += 1
        if axis == 'yaw':
            self._publish(angular_z=amount)
            amount_text = "angular.z=%+.2f deg" % math.degrees(amount)
        elif axis == 'y':
            self._publish(linear_y=amount)
            amount_text = "linear.y=%+.2f mm" % (1000.0 * amount)
        else:
            self._publish(angular_x=amount)
            amount_text = "angular.x=%+.2f deg" % math.degrees(amount)
        rospy.loginfo("vessel_tracking_example_2: refine %s (%s): area %d px, best %d px -> %s",
                      axis, trial, area, self.best_area, amount_text)

    def _finish(self, reason, area):
        self.phase = 'done'
        rospy.loginfo("vessel_tracking_example_2: refine finished (%s): area %d px; yaw step %.2f deg, "
                      "y step %.2f mm, roll step %.2f deg; holding", reason, area,
                      math.degrees(self.step['yaw']), 1000.0 * self.step['y'], math.degrees(self.step['roll']))

    def _publish(self, linear_x=0.0, linear_y=0.0, angular_x=0.0, angular_z=0.0):
        twist = Twist()
        twist.linear.x = float(linear_x)
        twist.linear.y = float(linear_y)
        twist.angular.x = float(angular_x)
        twist.angular.z = float(angular_z)
        self.action_pub.publish(twist)


def main():
    rospy.init_node('vessel_tracking_example_node')
    try:
        VesselTrackingExample()
        rospy.spin()
    except (ValueError, rospy.ROSException) as error:
        rospy.logfatal("vessel_tracking_example_2: startup failed: %s", error)


if __name__ == '__main__':
    main()

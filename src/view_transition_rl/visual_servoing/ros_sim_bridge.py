"""Run a ROS1 controller node script unchanged in the simulation (run.py --ros-node SCRIPT).

The script is loaded with stand-in rospy, geometry_msgs.msg and sensor_msgs.msg modules
driven by a simulated clock. Each simulation step is one command period:

  1. The clock advances by the node's command period, so masks and commands look settled.
     The period is the longest rospy.Timer period, else the ~command_period_sec the node
     read, else 1 s.
  2. The simulated mask is published to the node's sensor_msgs/Image subscribers (mono8).
     By default it is mirrored like the robot's image (image_x_sign=-1), as the ROS nodes
     assume, so their robot parameters (e.g. direction_sign=-1) work unchanged.
  3. The node runs once. Every rospy.Timer fires, and a node with its own
     `while not rospy.is_shutdown(): ... rate.sleep()` loop runs one iteration.
  4. The first geometry_msgs/Twist published on the action topic becomes the step's action.
     Linear x/y (m) become mm along the probe's x/y; angular (a rotation vector) becomes
     Rx Ry Rz angles. As with probe_scan_motion_node, later Twists in the same step are
     dropped. The simulator keeps skin contact itself, so linear.z is ignored.
     No Twist means hold (zero motion).

rospy.get_param returns the overrides given (names without "~"), else the node's default.
The node's log lines are printed with a [ros] prefix; the last one is shown as the phase
in the 3D view.

Supported rospy calls: Publisher, Subscriber, Timer, Rate, sleep, spin, get_param,
has_param, set_param, get_time, Time.now, Duration, is_shutdown, init_node, on_shutdown
and the log functions. That covers vessel_tracking_example_3.py,
vessel_tracking_example_2_max.py and controller_max_rosnode.py. Nodes that need other
messages (e.g. lwr_controllers) cannot be loaded.
"""

import importlib.util
import sys
import threading
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .controllers import Controller, rotation_matrix, xyz_angles


class Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class Twist:
    def __init__(self, linear=None, angular=None):
        self.linear = Vector3() if linear is None else linear
        self.angular = Vector3() if angular is None else angular


class Header:
    def __init__(self, seq=0, stamp=None, frame_id=""):
        self.seq, self.stamp, self.frame_id = seq, stamp, frame_id


class Image:
    def __init__(self, header=None, height=0, width=0, encoding="", is_bigendian=0, step=0, data=b""):
        self.header = Header() if header is None else header
        self.height, self.width, self.encoding = height, width, encoding
        self.is_bigendian, self.step, self.data = is_bigendian, step, data


def _message_module(name, **classes):
    module = types.ModuleType(name)
    module.__dict__.update(classes)
    return module


class SimRos:
    """The state behind the stand-in rospy: clock, parameters, topics, timers and the node's own thread."""

    def __init__(self, params, action_topic="/probe_action"):
        self.time = 0.0
        self.params = dict(params)
        self.read_params = {}  # parameter name -> value the node got from get_param
        self.action_topic = action_topic
        self.subscribers = []  # (message class, callback)
        self.timers = []       # [period s, callback, oneshot]
        self.published = []   # Twists published on the action topic during the current step
        self.last_log = ""
        self.shutdown = False
        self._logged = {}      # (level, format) -> time, for the _throttle and _once variants
        self._shutdown_hooks = []
        self._thread, self._thread_done, self._error = None, False, None
        self._node_turn = threading.Semaphore(0)  # the node thread may run one loop iteration
        self._sim_turn = threading.Semaphore(0)   # the node thread is waiting again (or finished)
        self.modules = {
            "rospy": self._rospy(),
            "geometry_msgs": types.ModuleType("geometry_msgs"),
            "geometry_msgs.msg": _message_module("geometry_msgs.msg", Twist=Twist, Vector3=Vector3),
            "sensor_msgs": types.ModuleType("sensor_msgs"),
            "sensor_msgs.msg": _message_module("sensor_msgs.msg", Image=Image),
        }

    @property
    def period(self):
        """Simulated seconds per step."""
        if self.timers:
            return max(timer[0] for timer in self.timers)
        return float(self.read_params.get("command_period_sec", 1.0))

    @contextmanager
    def installed(self):
        """The stand-in modules in sys.modules, for imports at load time and inside the node's functions."""
        saved = {name: sys.modules.get(name) for name in self.modules}
        sys.modules.update(self.modules)
        try:
            yield
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    def start(self, script):
        """Load the script and run its main() in the node thread until it waits for the first step."""
        script = Path(script)
        spec = importlib.util.spec_from_file_location(f"ros_node_{script.stem}", script)
        module = importlib.util.module_from_spec(spec)
        with self.installed():
            spec.loader.exec_module(module)
            if not hasattr(module, "main"):
                raise RuntimeError(f"{script.name} has no main() to start the node")

            def target():
                try:
                    module.main()
                except BaseException as error:  # reported in the simulation's thread
                    self._error = error
                finally:
                    self._thread_done = True
                    self._sim_turn.release()

            self._thread = threading.Thread(target=target, name=f"ros node {script.stem}", daemon=True)
            self._thread.start()
            self._sim_turn.acquire()
        self._raise_node_error()
        if not self.timers and self._thread_done:
            raise RuntimeError(f"{script.name}: the node set up no rospy.Timer and runs no loop "
                               f"(last log: {self.last_log or 'none'})")

    def step(self, mask, first):
        """Publish mask (uint8, as the robot would send it), run the node once, return the Twists it sent."""
        if not first:
            self.time += self.period
        self.published = []
        height, width = mask.shape
        msg = Image(Header(stamp=self.modules["rospy"].Time(self.time)), height, width, "mono8", 0, width,
                    np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
        with self.installed():
            for message_class, callback in list(self.subscribers):
                if message_class is Image:
                    callback(msg)
            event = types.SimpleNamespace(current_real=self.modules["rospy"].Time(self.time),
                                          current_expected=self.modules["rospy"].Time(self.time),
                                          last_real=None, last_expected=None, last_duration=0.0)
            for timer in list(self.timers):
                timer[1](event)
                if timer[2] and timer in self.timers:
                    self.timers.remove(timer)  # oneshot
            if self._thread is not None and not self._thread_done:
                self._node_turn.release()  # one iteration of the node's own loop (or spin)
                self._sim_turn.acquire()
        self._raise_node_error()
        return self.published

    def close(self):
        self.shutdown = True
        for hook in self._shutdown_hooks:
            hook()
        if self._thread is not None and not self._thread_done:
            self._node_turn.release()
            self._thread.join(timeout=1.0)

    def _raise_node_error(self):
        if self._error is not None:
            error, self._error = self._error, None
            raise RuntimeError(f"the ROS node failed: {error!r}") from error

    def _wait_for_step(self, interrupt):
        """In the node thread (rate.sleep, rospy.sleep, spin): hand over to the simulation until its next step."""
        if threading.current_thread() is not self._thread:
            return  # e.g. rospy.sleep inside a timer callback, which runs in the simulation's thread
        self._sim_turn.release()
        self._node_turn.acquire()
        if self.shutdown and interrupt:
            raise self.modules["rospy"].ROSInterruptException("simulation closed")

    def _log(self, level, msg, args, period=None, once=False):
        key = (level, msg)
        last = self._logged.get(key)
        if (once and last is not None) or (period is not None and last is not None and self.time - last < period):
            return
        self._logged[key] = self.time
        text = str(msg) % args if args else str(msg)
        print(f"[ros {level}] {text}")
        self.last_log = text.split(": ", 1)[-1]  # without the "node name: " prefix

    def _rospy(self):
        ros = self
        rospy = types.ModuleType("rospy")
        missing = object()

        class ROSException(Exception):
            pass

        class ROSInterruptException(ROSException):
            pass

        class Duration:
            def __init__(self, secs=0.0, nsecs=0):
                self._secs = float(secs) + 1e-9 * nsecs

            def to_sec(self):
                return self._secs

        class Time(Duration):
            @staticmethod
            def now():
                return Time(ros.time)

        class Publisher:
            def __init__(self, name, data_class, *args, **kwargs):
                self.name = name

            def publish(self, msg):
                if self.name == ros.action_topic and isinstance(msg, Twist):
                    ros.published.append(msg)

        class Subscriber:
            def __init__(self, name, data_class, callback=None, callback_args=None, *args, **kwargs):
                if callback is not None:
                    self.entry = (data_class, callback if callback_args is None
                                  else lambda msg: callback(msg, callback_args))
                    ros.subscribers.append(self.entry)

            def unregister(self):
                if getattr(self, "entry", None) in ros.subscribers:
                    ros.subscribers.remove(self.entry)

        class Timer:
            def __init__(self, period, callback, oneshot=False, *args, **kwargs):
                self.entry = [period.to_sec(), callback, oneshot]
                ros.timers.append(self.entry)

            def shutdown(self):
                if self.entry in ros.timers:
                    ros.timers.remove(self.entry)

        class Rate:
            def __init__(self, hz, *args, **kwargs):
                pass

            def sleep(self):
                ros._wait_for_step(interrupt=True)

        def get_param(name, default=missing):
            key = name.lstrip("~/")
            if key in ros.params:
                value = ros.params[key]
            elif default is not missing:
                value = default
            else:
                raise KeyError(name)
            ros.read_params[key] = value
            return value

        def set_param(name, value):
            ros.params[name.lstrip("~/")] = value

        def spin():
            while not ros.shutdown:
                ros._wait_for_step(interrupt=False)

        rospy.__dict__.update(
            ROSException=ROSException, ROSInterruptException=ROSInterruptException, Duration=Duration,
            Time=Time, Publisher=Publisher, Subscriber=Subscriber, Timer=Timer, Rate=Rate,
            get_param=get_param, set_param=set_param, has_param=lambda name: name.lstrip("~/") in ros.params,
            get_time=lambda: ros.time, get_rostime=lambda: Time(ros.time), is_shutdown=lambda: ros.shutdown,
            init_node=lambda *args, **kwargs: None, get_name=lambda: "/sim_node", spin=spin,
            sleep=lambda duration: ros._wait_for_step(interrupt=True),
            on_shutdown=ros._shutdown_hooks.append, signal_shutdown=lambda reason="": setattr(ros, "shutdown", True),
        )
        for level in ("debug", "info", "warn", "err", "fatal"):
            def log(msg, *args, level=level, **kwargs):
                if level != "debug":
                    ros._log(level, msg, args)

            def log_throttle(period, msg, *args, level=level, **kwargs):
                if level != "debug":
                    ros._log(level, msg, args, period=period)

            def log_once(msg, *args, level=level, **kwargs):
                if level != "debug":
                    ros._log(level, msg, args, once=True)

            setattr(rospy, "log" + level, log)
            setattr(rospy, "log" + level + "_throttle", log_throttle)
            setattr(rospy, "log" + level + "_once", log_once)
        return rospy


def twist_to_action(twist):
    """[dx, dy, rx, ry, rz] (mm, rad) of a probe-frame Twist (linear in m, angular as a rotation vector)."""
    if abs(twist.linear.z) > 1e-12:
        print("[ros sim] linear.z ignored: the simulator keeps skin contact itself")
    rotation = rotation_matrix(np.array([twist.angular.x, twist.angular.y, twist.angular.z], dtype=float))
    return np.array([1000.0 * twist.linear.x, 1000.0 * twist.linear.y, *xyz_angles(rotation)])


def resolve_script(script):
    """A path to a node script, or the name of one in this folder (with or without .py)."""
    path = Path(script)
    if path.suffix != ".py":
        path = path.with_name(path.name + ".py")
    if not path.exists():
        path = Path(__file__).resolve().parent / path.name
    if not path.exists():
        raise FileNotFoundError(f"no ROS node script {script!r} (as a path or in {Path(__file__).parent})")
    return path


class RosNodeController(Controller):
    """A ROS1 node script, unchanged, as a simulation controller (see the module docstring).

    params: parameter overrides (names without "~"); image_x_sign: -1 mirrors the simulated mask
    like the robot's image (the ROS nodes' assumption), +1 passes it as is.
    """

    def __init__(self, script, params=None, image_x_sign=-1.0, **kwargs):
        self.script = resolve_script(script)
        self.params = dict(params or {})
        self.image_x_sign = image_x_sign
        self.ros = None
        super().__init__(**kwargs)

    def reset(self):
        super().reset()
        self.close()
        self.ros = None  # (re)started with the first mask
        self.phase_name = ""

    def close(self):
        if getattr(self, "ros", None) is not None:
            self.ros.close()

    def act(self, mask, measures):
        first = self.ros is None
        if first:
            self.ros = SimRos(self.params, self.params.get("action_topic", "/probe_action"))
            self.ros.start(self.script)
        twists = self.ros.step(mask[:, ::-1] if self.image_x_sign < 0 else mask, first)
        self.phase_name = self.ros.last_log
        if len(twists) > 1:
            print(f"[ros sim] {len(twists)} Twists in one step; only the first is executed, like on the robot")
        return twist_to_action(twists[0]) if twists else np.zeros(5)

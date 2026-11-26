# Ultrasound probe visual servoing

Mask-based control of an ultrasound probe: from the 480×480 binary vessel mask of each image,
a controller decides the next relative probe motion. The controller reconstructs the vessel
wall as a point cloud in the probe frame from known relative motions, fits a bent cylinder
to it, and moves the probe into the image plane that follows the vessel. No probe pose is
used or estimated.

The same controllers run in a self-contained vessel phantom simulator and on the real robot
through ROS1.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[gui]'       # add ,report for the report figures (matplotlib)
```

Python ≥ 3.10.

## Simulation

```bash
python src/view_transition_rl/visual_servoing/run.py --phantom curved_arc --offset-x 8 --delay 0.5
python src/view_transition_rl/visual_servoing/run.py --no-view --output outputs/visual_servoing/run
```

The first command opens a live 3D view (probe, vessel, phantom box, mask with the red
boundary) and the reconstructed point cloud with its fits. `--help` lists all options.

| Keys | Effect |
| --- | --- |
| W/A/S/D | Move the probe along its own y/x. The controller is told about the move (known motion). |
| Arrow keys | Move the body under the probe. The controller is not told (unknown motion). |

Phantoms (`--phantom`):
- `reference`: a vessel reconstructed from a real scan.
- `vessel_no_hole`: a vessel tilted downward by 8° along +Y in a 70×190×40 mm phantom.
- `curved_arc`: a 4 mm vessel bent with a 20 mm radius in a 100×100×40 mm phantom.

## Real robot (ROS1)

This repository is the catkin package `medical_robotics`:

```bash
roslaunch medical_robotics sequential_servo.launch     # controller_rosnode.py: pose-free sequential controller
roslaunch medical_robotics tooltip_servo.launch        # controller_tooltip_rosnode.py: uses the measured tooltip pose
roslaunch medical_robotics controller_max.launch       # controller_max_rosnode.py: area-change template
```

- The nodes read the mask from `/vessel_segmentation_node/vessel_mask` and publish relative
  probe-frame motions as `geometry_msgs/Twist` on `/probe_action`.
- The sequential and tooltip nodes start paused: press Enter to start the controller. W/A/S/D
  and R/F move the probe by hand. The area-change template starts right away and has no keys.
- The image-to-probe values are launch arguments and are not calibrated: `fov_width_mm`,
  `fov_depth_mm` and `image_x_sign`.
- The end-effector → probe transform (`probe_length`, `probe_y_offset`, `probe_z_rotation_deg`)
  comes from `ultrasound_probe_toolkit/config/probe_calibration.yaml`.

## Layout

| Location | Contents |
| --- | --- |
| `src/view_transition_rl/visual_servoing/` | Mask features, cylinder and plane fits, controllers, simulation loop, ROS nodes, report figures |
| `src/view_transition_rl/simulation/` | Phantom simulator (`PhantomEnv`), geometry, 3D views, bundled meshes and calibrations |
| `launch/` | ROS launch files |

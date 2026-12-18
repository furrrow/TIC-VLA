# DynaNav

DynaNav is the Isaac Sim benchmark environment used by TIC-VLA. It contains the benchmark runner, benchmark configs, TIC-VLA behavior scripts, and local scene assets. 

## Setup

Install Isaac Sim and the DynaNav Python dependencies from the repository root first:

```bash
source .env.testing
"${ISAAC_SIM_PYTHON}" -m pip install -e .
"${ISAAC_SIM_PYTHON}" -m pip install -r requirements-test.txt
```

Edit `.env.testing` before running so it points to your Isaac Sim install, model, and checkpoint.

## Run

Run the smoke benchmark from the repository root:

```bash
DynaNav/run_benchmark.sh DynaNav/configs/benchmark_example.yaml
# Full benchmark set:
DynaNav/run_benchmark.sh DynaNav/configs/benchmark_full.yaml
```

### Benchmark workflow

`run_benchmark.sh` starts `benchmark.py` with Isaac Sim Python. The execution path is:

```text
main() in parent process: validate config and select episodes
  └─ run_episode_in_subprocess() for each selected episode
       └─ main() in a new child process, with --child
            └─ run_child_episode(): create and close SimulationApp
                 └─ BenchmarkRunner.run_single_episode_worker()
                      └─ BenchmarkRunner.run_episode()
```

The worker collects metrics and cleans up episode resources. The child writes one JSON result; the parent reads it and saves incremental and final results under `DynaNav/benchmark_results/<run_id>/`.

The child process exits after its episode, so the next episode starts with a fresh SimulationApp. There is no separate `run_benchmark()` method in the current workflow.

### Nova Carter ROS camera and episode video

From the repository root, launch a Nova Carter benchmark in ROS mode:

```bash
DynaNav/run_sim.sh DynaNav/configs/benchmark_example.yaml --record-third-person
```

The launcher defaults to `ticvla_ros` and reads its ROS environment from `.env.testing`.
Isaac Sim publishes compressed forward RGB on `/isaacsim/camera/front/image_raw/compressed`,
front depth on `/isaacsim/camera/front/depth/image_raw`, and odometry on `/isaacsim/odom`
with shared simulation timestamps. The depth topic uses best-effort QoS and publishes
`sensor_msgs/msg/Image` frames encoded as `32FC1` in meters along the camera's forward
axis. Pixels with no hit are positive infinity. Isaac Sim also publishes
`/clock` and the episode metadata on `/isaacsim/episode`. A ROS 2 node can check the
front feed with `ros2 topic hz /isaacsim/camera/front/image_raw/compressed`.

Use `infer_ros.py --robot sim_nova --instruction "…"` from a ROS Python environment
for inference. To drive the robot, run a controller that consumes the policy waypoints
and publishes `geometry_msgs/Twist` on `/isaacsim/cmd_vel`. Without fresh commands,
the robot stays stationary and the camera feed remains available.

With `--record-third-person`, each episode writes a 10 fps MP4 to
`${TICVLA_LOG_DIR}/<run_id>/<episode_name>/third_person.mp4`. The default log root is
`DynaNav/logs` when launched with the benchmark script. Encoding runs on a worker
thread, and the video is finalized when the episode stops.

## Data Collection

Data collection uses Isaac Sim Python and the configs in `configs/data_collection/`:

```bash
source .env.testing
cd DynaNav

"${ISAAC_SIM_PYTHON}" collect_data.py -c configs/data_collection/office.yaml
"${ISAAC_SIM_PYTHON}" collect_data.py -c configs/data_collection/outdoor.yaml
"${ISAAC_SIM_PYTHON}" collect_data.py -c configs/data_collection/hospital.yaml
"${ISAAC_SIM_PYTHON}" collect_data.py -c configs/data_collection/warehouse.yaml
```

Each config writes data under `${TICVLA_DYNANAV_ROOT}/output/<scene>`. Use `--save_usd` to save the generated scene, `--debug_print` for verbose Isaac logs, and `--sensor_placment_file path/to/cameras.json` when using explicit camera placements.

To convert collected camera JSON poses into a trajectory CSV:

```bash
python camera_pose_trajectory.py output/office --out_csv output/office/trajectory.csv
```

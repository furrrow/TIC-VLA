"""Bridge Nova Carter's camera, odometry, and wheel commands to ROS 2."""

import cv2
import json
import os
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import yaml
import carb
import omni.usd
import omni.replicator.core as rep
from omni.kit.scripting import BehaviorScript
from isaacsim.robot.wheeled_robots.robots import WheeledRobot
from isaacsim.robot.wheeled_robots.controllers.differential_controller import DifferentialController
from isaacsim.core.utils.rotations import quat_to_rot_matrix

import rclpy
from builtin_interfaces.msg import Time
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
import benchmark_runtime as runtime
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


IMAGE_TOPIC = "/isaacsim/camera/front/image_raw/compressed"
DEPTH_TOPIC = "/isaacsim/camera/front/depth/image_raw"
FRONT_CAMERA_FRAME = "front_camera"
ODOM_TOPIC = "/isaacsim/odom"
CMD_VEL_TOPIC = os.environ.get("TICVLA_CMD_VEL_TOPIC", "/isaacsim/cmd_vel")
EPISODE_TOPIC = "/isaacsim/episode"
COMMAND_TIMEOUT_S = 1.0
ROBOT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "robot.yaml"
VIDEO_FPS = 10


def read_bgr(annotator):
    frame = annotator.get_data()
    if getattr(frame, "ndim", None) != 3 or not frame.size:
        return None
    conversion = {3: cv2.COLOR_RGB2BGR, 4: cv2.COLOR_RGBA2BGR}.get(frame.shape[2])
    if conversion is None:
        return None
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return cv2.cvtColor(frame, conversion)


class NovaCarterROSBridge(BehaviorScript):
    """Isaac-thread publisher for one benchmark child and one robot."""

    def on_init(self):
        self._benchmark_context = runtime.get(str(self.prim_path))
        self._benchmark_context.ros_cleanup = self._close
        self._robot = WheeledRobot(
            prim_path=str(self.prim_path),
            name="nova_carter_ros_bridge",
            wheel_dof_names=["joint_wheel_left", "joint_wheel_right"],
            create_robot=False,
        )
        self._node = None
        self._controller = DifferentialController(
            name="nova_carter_ros_differential_controller", wheel_radius=0.152, wheel_base=0.413
        )
        self._command = (0.0, 0.0)
        self._command_time = None
        self._owns_rclpy = False
        self._render_product = None
        self._annotator = None
        self._depth_annotator = None
        self._closed = False
        self._video_product = None
        self._video_annotator = None
        self._video_executor = None
        self._video_future = None
        self._video_writer = None
        self._video_start = None
        self._next_video_slot = 0
        self._previous_video_frame = None

    def on_play(self):
        if self._node is not None:
            return
        self._closed = False
        try:
            self._start()
        except Exception as exc:
            self._benchmark_context.failure_reason = f"Nova Carter ROS bridge startup failed: {exc}"
            carb.log_error(self._benchmark_context.failure_reason)
            self._close()

    def _start(self):
        self._benchmark_context.ros_cleanup = self._close
        self._command = (0.0, 0.0)
        self._command_time = None
        with ROBOT_CONFIG.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)["sim_nova"]
        self._max_v, self._max_w = float(config["max_v"]), float(config["max_w"])
        if not np.isfinite([self._max_v, self._max_w]).all() or min(self._max_v, self._max_w) < 0:
            raise ValueError("sim_nova speed limits must be finite and nonnegative")
        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True
        if self._node is None:
            self._node = rclpy.create_node("ticvla_simulation")
            self._image_pub = self._node.create_publisher(CompressedImage, IMAGE_TOPIC, 10)
            self._depth_pub = self._node.create_publisher(Image, DEPTH_TOPIC, qos_profile_sensor_data)
            self._odom_pub = self._node.create_publisher(Odometry, ODOM_TOPIC, 10)
            self._cmd_sub = self._node.create_subscription(Twist, CMD_VEL_TOPIC, self._on_command, 10)
            self._clock_pub = self._node.create_publisher(Clock, "/clock", 10)
            episode_qos = QoSProfile(depth=1)
            episode_qos.reliability = ReliabilityPolicy.RELIABLE
            episode_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
            self._episode_pub = self._node.create_publisher(String, EPISODE_TOPIC, episode_qos)
        if not getattr(self._robot, "_initialized", False):
            self._robot.initialize()
        if self._annotator is None:
            self._render_product = self._create_render_product(
                "front_hawk/left/camera_left", (1920, 1080)
            )
            self._annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            self._annotator.attach([self._render_product])
            self._depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self._depth_annotator.attach([self._render_product])
        episode = self._benchmark_context
        if episode.record_third_person:
            self._start_video(episode)
        message = String()
        message.data = json.dumps({
            "episode_id": f"{episode.run_id}:{episode.episode_name}:{os.getpid()}",
            "run_id": episode.run_id,
            "episode_name": episode.episode_name,
            "instruction": episode.instruction,
            "robot_type": "nova_carter",
            "state": "started",
        })
        self._episode_pub.publish(message)

    def _on_command(self, msg: Twist):
        if not np.isfinite([msg.linear.x, msg.angular.z]).all():
            return
        self._command = (
            float(np.clip(msg.linear.x, -self._max_v, self._max_v)),
            float(np.clip(msg.angular.z, -self._max_w, self._max_w)),
        )
        self._command_time = time.monotonic()

    def _create_render_product(self, camera, resolution):
        path = f"{self.prim_path}/chassis_link/{camera}"
        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath(path).IsValid():
            raise RuntimeError(f"Missing camera prim: {path}")
        return rep.create.render_product(path, resolution=resolution)

    def _start_video(self, episode):
        try:
            self._video_path = Path(episode.log_dir) / episode.run_id / episode.episode_name / "third_person.mp4"
            self._video_path.parent.mkdir(parents=True, exist_ok=True)
            self._video_product = self._create_render_product("third_person_view_cam", (1280, 720))
            self._video_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            self._video_annotator.attach([self._video_product])
            self._video_start = None
            self._next_video_slot = 0
            self._previous_video_frame = None
            self._video_executor = ThreadPoolExecutor(max_workers=1)
        except Exception as exc:
            carb.log_warn(f"Third-person recording unavailable: {exc}")

    def _record_video(self, current_time):
        if self._video_executor is None:
            return
        try:
            if self._video_future is not None:
                if not self._video_future.done():
                    return
                future, self._video_future = self._video_future, None
                future.result()
            if self._video_start is None:
                self._video_start = current_time
            slot = int((current_time - self._video_start) * VIDEO_FPS + 1e-6)
            if slot < self._next_video_slot:
                return
            frame = read_bgr(self._video_annotator)
            if frame is None:
                if self._previous_video_frame is None:
                    self._video_start = None
                return
            # Keep playback aligned to simulation time when the encoder is busy.
            self._video_future = self._video_executor.submit(
                self._write_video, frame, self._previous_video_frame, slot - self._next_video_slot
            )
            self._previous_video_frame = frame
            self._next_video_slot = slot + 1
        except Exception as exc:
            carb.log_warn(f"Third-person recording failed: {exc}")
            self._finish_video()

    def _write_video(self, frame, previous_frame, repeats):
        if self._video_writer is None:
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(self._video_path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (width, height)
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Cannot open MP4 writer: {self._video_path}")
            self._video_writer = writer
        for _ in range(repeats):
            self._video_writer.write(previous_frame)
        self._video_writer.write(frame)

    def _finish_video(self):
        if self._video_executor is not None:
            self._video_executor.shutdown()
            self._video_executor = None
        if self._video_future is not None:
            try:
                self._video_future.result()
            except Exception as exc:
                carb.log_warn(f"Failed to finish third-person recording: {exc}")
            self._video_future = None
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

    def on_update(self, current_time: float, delta_time: float):
        if self._node is not None:
            rclpy.spin_once(self._node, timeout_sec=0.0)
        if self._closed or self._node is None or not self._robot.is_valid():
            return
        command_fresh = (
            self._command_time is not None
            and time.monotonic() - self._command_time < COMMAND_TIMEOUT_S
        )
        command = self._command if command_fresh else (0.0, 0.0)
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        base_prim = stage.GetPrimAtPath(f"{self.prim_path}/chassis_link")
        if not base_prim or not base_prim.IsValid():
            return
        transform = omni.usd.get_world_transform_matrix(base_prim)
        position = transform.ExtractTranslation()
        action = self._controller.forward(command=np.asarray(command, dtype=np.float32))
        self._robot.apply_wheel_actions(action)

        sec, nanosec = divmod(max(0, round(current_time * 1_000_000_000)), 1_000_000_000)
        stamp = Time(sec=sec, nanosec=nanosec)
        self._clock_pub.publish(Clock(clock=stamp))
        rotation = transform.ExtractRotation().GetQuat()
        q_wxyz = np.array([rotation.GetReal(), *rotation.GetImaginary()], dtype=np.float64)
        world_from_base = quat_to_rot_matrix(q_wxyz)
        linear_world = self._robot.get_linear_velocity()
        angular_world = self._robot.get_angular_velocity()
        linear_base = world_from_base.T @ np.asarray(
            linear_world if linear_world is not None else np.zeros(3), dtype=np.float64
        )
        angular_base = world_from_base.T @ np.asarray(
            angular_world if angular_world is not None else np.zeros(3), dtype=np.float64
        )

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = map(float, position)
        odom.pose.pose.orientation.w = float(q_wxyz[0])
        odom.pose.pose.orientation.x = float(q_wxyz[1])
        odom.pose.pose.orientation.y = float(q_wxyz[2])
        odom.pose.pose.orientation.z = float(q_wxyz[3])
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = map(float, linear_base)
        odom.twist.twist.angular.x, odom.twist.twist.angular.y, odom.twist.twist.angular.z = map(float, angular_base)
        self._odom_pub.publish(odom)

        self._publish_front_image(stamp)
        self._publish_front_depth(stamp)
        self._record_video(current_time)

    def _publish_front_image(self, stamp):
        bgr = read_bgr(self._annotator)
        if bgr is None:
            return
        encoded, jpeg = cv2.imencode(".jpg", bgr)
        if not encoded:
            carb.log_warn("Failed to JPEG-encode front camera frame")
            return
        image = CompressedImage()
        image.header.stamp = stamp
        image.header.frame_id = FRONT_CAMERA_FRAME
        image.format = "jpeg"
        image.data = jpeg.tobytes()
        self._image_pub.publish(image)

    def _publish_front_depth(self, stamp):
        if not self._depth_pub.get_subscription_count():
            return
        depth = self._depth_annotator.get_data()
        if getattr(depth, "ndim", None) == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if getattr(depth, "ndim", None) != 2 or not depth.size:
            return

        depth = np.array(depth, dtype="<f4", order="C", copy=True)
        depth[depth == 0] = np.inf  # Replicator uses zero for pixels with no hit.
        image = Image()
        image.header.stamp = stamp
        image.header.frame_id = FRONT_CAMERA_FRAME
        image.height, image.width = depth.shape
        image.encoding = "32FC1"
        image.is_bigendian = 0
        image.step = image.width * depth.itemsize
        image.data = array("B", depth.tobytes())
        self._depth_pub.publish(image)

    def on_stop(self):
        self._close()

    def on_destroy(self):
        self._close()

    def _close(self):
        if self._closed:
            return
        self._closed = True
        if self._benchmark_context.ros_cleanup == self._close:
            self._benchmark_context.ros_cleanup = None
        self._command = (0.0, 0.0)
        self._command_time = None
        try:
            if self._robot.is_valid():
                action = self._controller.forward(command=np.zeros(2, dtype=np.float32))
                self._robot.apply_wheel_actions(action)
        except Exception as exc:
            carb.log_warn(f"Failed to stop Nova Carter wheels: {exc}")
        self._finish_video()
        for annotator, product in (
            (self._annotator, self._render_product),
            (self._depth_annotator, self._render_product),
            (self._video_annotator, self._video_product),
        ):
            try:
                if annotator is not None and product is not None:
                    annotator.detach()
            except Exception as exc:
                carb.log_warn(f"Failed to detach camera annotator: {exc}")
        for product in (self._render_product, self._video_product):
            try:
                if product is not None:
                    product.destroy()
            except Exception as exc:
                carb.log_warn(f"Failed to destroy camera render product: {exc}")
        self._annotator = self._render_product = None
        self._depth_annotator = None
        self._video_annotator = self._video_product = None
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._owns_rclpy:
            rclpy.try_shutdown()
            self._owns_rclpy = False

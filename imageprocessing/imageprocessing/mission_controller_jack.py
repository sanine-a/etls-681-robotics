import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String, Float32, Bool
from nav_msgs.msg import Odometry


class MissionControllerJack(Node):
    def __init__(self):
        super().__init__('mission_controller_jack')

        # --- Proportional Steering & Camera Offset ---
        # Camera is 8 cm to the right of robot center; tune setpoint & kp on hardware
        self.kp = 0.6
        self.max_angular_z = 0.6
        self.drive_speed = 0.08
        self.camera_offset_setpoint = -0.35

        # --- Bottle Distance & Final Creep (~24 cm camera bottom threshold) ---
        self.bottle_bottom_threshold = 0.92
        self.creep_speed = 0.08
        # Set creep_duration_sec so creep_speed * duration covers the remaining distance
        self.creep_duration_sec = 1.5

        # --- Turn & Backup Parameters ---
        self.turn_speed = 0.55
        self.extra_turn = 0.2
        self.turn_180_duration_sec = (math.pi / self.turn_speed) + self.extra_turn
        self.return_heading_offset_rad = 0.5
        self.backup_speed = -0.08
        self.backup_duration_sec = 1.3

        # --- Inspection & Gesture Debounce ---
        self.inspect_duration_sec = 2.0
        self.bottle_votes_needed = 3
        self.gesture_trigger_count = 3
        self.person_votes_needed = 3
        self.person_votes_limit = 10
        self.bottle_votes_limit = 10

        # --- Subscribers ---
        self.create_subscription(String, '/vision/gesture_labels', self.gesture_callback, 10)
        self.create_subscription(Bool, '/vision/bottle_detected', self.bottle_detected_callback, 10)
        self.create_subscription(Float32, '/vision/bottle_error', self.bottle_error_callback, 10)
        self.create_subscription(Float32, '/vision/bottle_bottom_norm', self.bottle_bottom_callback, 10)
        self.create_subscription(Bool, '/vision/person_detected', self.person_detected_callback, 10)
        self.create_subscription(Float32, '/vision/person_error', self.person_error_callback, 10)
        self.create_subscription(String, '/arm/status', self.arm_status_callback, 10)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        # --- Publishers ---
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.arm_cmd_pub = self.create_publisher(String, '/arm/command', 10)

        # --- Latest Sensor State ---
        self.current_gesture = "None"
        self.bottle_detected = False
        self.bottle_error = 0.0
        self.bottle_bottom_norm = 0.0
        self.person_detected = False
        self.person_error = 0.0
        self.arm_status = "IDLE"
        self.current_pose = None

        # --- Debounce & Distance Tracking ---
        self.thumbs_up_count = 0
        self.open_hand_count = 0
        self.bottle_votes = 0
        self.person_votes = 0
        self.start_pose = None

        # --- Mission State ---
        self.state = "IDLE"
        self.state_start_time = self.now_sec()
        self.arm_command_sent = False
        self.go_to_person = True
        self.have_bottle = False

        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info("MissionControllerJack ready.")

    def now_sec(self):
        return self.get_clock().now().nanoseconds / 1e9

    def gesture_callback(self, msg):
        self.current_gesture = msg.data.strip()

    def bottle_detected_callback(self, msg):
        self.bottle_detected = bool(msg.data)

    def bottle_error_callback(self, msg):
        self.bottle_error = float(msg.data)

    def bottle_bottom_callback(self, msg):
        self.bottle_bottom_norm = float(msg.data)

    def person_detected_callback(self, msg):
        self.person_detected = bool(msg.data)

    def person_error_callback(self, msg):
        self.person_error = float(msg.data)

    def arm_status_callback(self, msg):
        self.arm_status = msg.data.strip()

    def odom_callback(self, msg):
        self.current_pose = msg.pose.pose

    def publish_twist(self, linear_x=0.0, angular_z=0.0):
        twist = Twist()
        twist.linear.x = float(linear_x)
        twist.angular.z = float(angular_z)
        self.cmd_vel_pub.publish(twist)

    def publish_stop(self):
        self.publish_twist(0.0, 0.0)

    def send_arm_command(self, cmd_text):
        msg = String()
        msg.data = cmd_text
        self.arm_cmd_pub.publish(msg)
        self.get_logger().info(f"Sent /arm/command: '{cmd_text}'")

    def transition_to(self, new_state):
        self.state = new_state
        self.state_start_time = self.now_sec()
        self.arm_command_sent = False
        self.thumbs_up_count = 0
        self.open_hand_count = 0
        if new_state == "VERIFY_BOTTLE":
            self.bottle_votes = 0
        if new_state == "VERIFY_PERSON":
            self.person_votes = 0
        if new_state == "IDLE":
            self.go_to_person = True
        self.get_logger().info(f"State -> {new_state}")

    def update_gesture_counts(self):
        if self.current_gesture == "thumbs_up":
            self.thumbs_up_count = min(10, self.thumbs_up_count + 1)
            self.open_hand_count = max(0, self.open_hand_count - 1)
        elif self.current_gesture == "open_hand":
            self.open_hand_count = min(10, self.open_hand_count + 1)
            self.thumbs_up_count = max(0, self.thumbs_up_count - 1)
        else:
            self.thumbs_up_count = max(0, self.thumbs_up_count - 1)
            self.open_hand_count = max(0, self.open_hand_count - 1)

    def proportional_steer(self, raw_error):
        error = raw_error - self.camera_offset_setpoint
        angular_z = -self.kp * error
        return max(-self.max_angular_z, min(self.max_angular_z, angular_z))

    def get_yaw(self, q):
        # Convert quaternion to yaw in radians
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def normalize_angle(self, angle):
        # Keep angle within [-pi, pi]
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle

    def control_loop(self):
        self.update_gesture_counts()
        elapsed = self.now_sec() - self.state_start_time

        if self.state == "IDLE":
            self.publish_stop()
            if self.thumbs_up_count >= self.gesture_trigger_count and self.current_pose is not None:
                self.start_pose = self.current_pose
                self.get_logger().info("Thumbs-up confirmed: starting mission.")
                self.transition_to("TURN_TO_SEARCH")

        elif self.state == "TURN_TO_SEARCH":
            if elapsed < self.turn_180_duration_sec:
                self.publish_twist(0.0, self.turn_speed)
            else:
                self.publish_stop()
                self.transition_to("VERIFY_BOTTLE")

        elif self.state == "VERIFY_BOTTLE":
            self.publish_stop()
            if self.bottle_detected:
                self.bottle_votes = min(self.bottle_votes_limit, self.bottle_votes + 1)
            else:
                self.bottle_votes = max(0, self.bottle_votes - 1)

            if elapsed >= self.inspect_duration_sec:
                if self.bottle_votes >= self.bottle_votes_needed:
                    self.get_logger().info("Water bottle confirmed.")
                    self.transition_to("DRIVE_TO_BOTTLE")
                else:
                    self.get_logger().info("No water bottle found: returning to idle.")
                    self.transition_to("RETURN_TO_START")

        elif self.state == "DRIVE_TO_BOTTLE":
            if self.bottle_bottom_norm >= self.bottle_bottom_threshold:
                self.publish_stop()
                self.get_logger().info("Bottle near ~24 cm camera limit: creeping forward.")
                self.transition_to("CREEP_TO_BOTTLE")
                return

            if self.bottle_detected:
                angular_z = self.proportional_steer(self.bottle_error)
                self.publish_twist(self.drive_speed, angular_z)
            else:
                # Drive straight if bottle briefly drops from view
                self.publish_twist(self.drive_speed, 0.0)

        elif self.state == "CREEP_TO_BOTTLE":
            if elapsed < self.creep_duration_sec:
                self.publish_twist(self.creep_speed, 0.0)
            else:
                self.publish_stop()
                self.transition_to("GRABBING")

        elif self.state == "GRABBING":
            self.publish_stop()
            if not self.arm_command_sent:
                self.send_arm_command("grab")
                self.arm_command_sent = True
            elif self.arm_status == "GRAB_COMPLETE":
                self.have_bottle = True
                self.transition_to("BACK_UP_WITH_BOTTLE")

        elif self.state == "BACK_UP_WITH_BOTTLE":
            if elapsed < self.backup_duration_sec:
                self.publish_twist(self.backup_speed, 0.0)
            else:
                self.publish_stop()
                self.transition_to("RETURN_TO_START")

        elif self.state == "VERIFY_PERSON":
            self.publish_stop()
            if self.person_detected:
                self.person_votes = min(self.person_votes_limit, self.person_votes + 1)
            else:
                self.person_votes = max(0, self.person_votes - 1)

            if elapsed >= self.inspect_duration_sec:
                if self.person_votes >= self.person_votes_needed:
                    self.get_logger().info("Person detected: driving toward person.")
                    self.transition_to("DRIVE_TO_PERSON")
                else:
                    self.go_to_person = False
                    self.get_logger().info("No person detected: returning to home position.")
                    self.transition_to("RELEASING_BOTTLE")

        elif self.state == "DRIVE_TO_PERSON":
            if self.open_hand_count >= self.gesture_trigger_count:
                self.publish_stop()
                self.get_logger().info("Open-hand gesture confirmed: placing bottle.")
                self.transition_to("RELEASING_BOTTLE")
                return

            if self.person_detected:
                angular_z = self.proportional_steer(self.person_error)
                self.publish_twist(self.drive_speed, angular_z)
            else:
                self.publish_twist(self.drive_speed, 0.0)

        elif self.state == "RELEASING_BOTTLE":
            self.publish_stop()
            if not self.arm_command_sent:
                self.send_arm_command("release")
                self.arm_command_sent = True
            elif self.arm_status == "RELEASE_COMPLETE":
                self.have_bottle = False
                if self.go_to_person:
                    self.transition_to("BACK_UP_AT_END")
                else:
                    self.transition_to("IDLE")

        elif self.state == "BACK_UP_AT_END":
            if elapsed < self.backup_duration_sec:
                self.publish_twist(self.backup_speed, 0.0)
            else:
                self.publish_stop()
                self.transition_to("RETURN_TO_START")

        elif self.state == "RETURN_TO_START":
            dx = self.start_pose.position.x - self.current_pose.position.x
            dy = self.start_pose.position.y - self.current_pose.position.y
            distance = math.hypot(dx, dy)

            # Stop driving once within 3 cm of start
            if distance < 0.03:
                self.publish_stop()
                self.transition_to("RETURN_ALIGN")
                return

            target_yaw = math.atan2(dy, dx)
            current_yaw = self.get_yaw(self.current_pose.orientation)
            yaw_error = self.normalize_angle(target_yaw - current_yaw)

            # Turn in place first if facing away from home (> ~23 degrees)
            if abs(yaw_error) > 0.4:
                linear_x = 0.0
            else:
                linear_x = min(self.drive_speed, 0.5 * distance)

            angular_z = max(-self.max_angular_z, min(self.max_angular_z, 0.7 * yaw_error))
            self.publish_twist(linear_x, angular_z)

        elif self.state == 'RETURN_ALIGN':
            target_yaw = self.normalize_angle(
                self.get_yaw(self.start_pose.orientation) + self.return_heading_offset_rad
            )
            current_yaw = self.get_yaw(self.current_pose.orientation)
            yaw_error = self.normalize_angle(target_yaw - current_yaw)

            # Stop once within ~2 degrees of original heading
            if abs(yaw_error) < 0.035:
                self.publish_stop()

                if self.have_bottle:
                    self.transition_to("VERIFY_PERSON")
                else:
                    self.transition_to("IDLE")
                    self.get_logger().info('Returned to start pose!')
                return

            angular_z = max(-self.max_angular_z, min(self.max_angular_z, 0.7 * yaw_error))
            self.publish_twist(0.0, angular_z)


def main(args=None):
    rclpy.init(args=args)
    node = MissionControllerJack()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
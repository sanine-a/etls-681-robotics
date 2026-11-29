import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String, Float32, Bool


class MissionControllerJack(Node):
    def __init__(self):
        super().__init__('mission_controller_jack')

        # --- Proportional Steering & Camera Offset ---
        # Camera is 8 cm to the right of robot center; tune setpoint & kp on hardware
        self.kp = 0.8
        self.max_angular_z = 0.8
        self.drive_speed = 0.12
        self.camera_offset_setpoint = -0.3

        # --- Bottle Distance & Final Creep (~24 cm camera bottom threshold) ---
        self.bottle_bottom_threshold = 0.92
        self.creep_speed = 0.08
        # Set creep_duration_sec so creep_speed * duration covers the remaining distance
        self.creep_duration_sec = 1.3

        # --- Turn & Backup Parameters ---
        self.turn_speed = 0.55
        self.turn_180_duration_sec = math.pi / self.turn_speed
        self.backup_speed = -0.08
        self.backup_duration_sec = 1.3

        # --- Inspection & Gesture Debounce ---
        self.inspect_duration_sec = 1.0
        self.bottle_votes_needed = 3
        self.gesture_trigger_count = 3

        # --- Subscribers ---
        self.create_subscription(String, '/vision/gesture_labels', self.gesture_callback, 10)
        self.create_subscription(Bool, '/vision/bottle_detected', self.bottle_detected_callback, 10)
        self.create_subscription(Float32, '/vision/bottle_error', self.bottle_error_callback, 10)
        self.create_subscription(Float32, '/vision/bottle_bottom_norm', self.bottle_bottom_callback, 10)
        self.create_subscription(Bool, '/vision/person_detected', self.person_detected_callback, 10)
        self.create_subscription(Float32, '/vision/person_error', self.person_error_callback, 10)
        self.create_subscription(String, '/arm/status', self.arm_status_callback, 10)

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

        # --- Debounce & Distance Tracking ---
        self.thumbs_up_count = 0
        self.open_hand_count = 0
        self.bottle_votes = 0
        self.approach_start_time = None
        self.approach_elapsed_sec = 0.0

        # --- Mission State ---
        self.state = "IDLE"
        self.state_start_time = self.now_sec()
        self.arm_command_sent = False

        self.timer = self.create_timer(0.1, self.control_loop)
        self.get_logger().info("MissionControllerJack initialized in IDLE state.")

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
        elif new_state == "DRIVE_TO_BOTTLE":
            self.approach_start_time = self.now_sec()
            self.approach_elapsed_sec = 0.0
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

    def control_loop(self):
        self.update_gesture_counts()
        elapsed = self.now_sec() - self.state_start_time

        if self.state == "IDLE":
            self.publish_stop()
            if self.thumbs_up_count >= self.gesture_trigger_count:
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
                self.bottle_votes = min(self.bottle_votes_needed, self.bottle_votes + 1)
            else:
                self.bottle_votes = max(0, self.bottle_votes - 1)

            if elapsed >= self.inspect_duration_sec:
                if self.bottle_votes >= self.bottle_votes_needed:
                    self.get_logger().info("Water bottle confirmed.")
                    self.transition_to("DRIVE_TO_BOTTLE")
                else:
                    self.get_logger().info("No water bottle found: returning to idle.")
                    self.transition_to("RETURN_IDLE_TURN")

        elif self.state == "RETURN_IDLE_TURN":
            if elapsed < self.turn_180_duration_sec:
                self.publish_twist(0.0, -self.turn_speed)
            else:
                self.publish_stop()
                self.transition_to("IDLE")

        elif self.state == "DRIVE_TO_BOTTLE":
            if self.approach_start_time is not None:
                self.approach_elapsed_sec = self.now_sec() - self.approach_start_time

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
                self.transition_to("BACK_UP_WITH_BOTTLE")

        elif self.state == "BACK_UP_WITH_BOTTLE":
            if elapsed < self.backup_duration_sec:
                self.publish_twist(self.backup_speed, 0.0)
            else:
                self.publish_stop()
                self.transition_to("TURN_TO_PERSON")

        elif self.state == "TURN_TO_PERSON":
            if elapsed < self.turn_180_duration_sec:
                self.publish_twist(0.0, self.turn_speed)
            else:
                self.publish_stop()
                if self.person_detected:
                    self.get_logger().info("Person detected: driving toward person.")
                    self.transition_to("DRIVE_TO_PERSON")
                else:
                    self.get_logger().info("No person detected: driving approach time fallback.")
                    self.transition_to("DRIVE_FALLBACK_DISTANCE")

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

        elif self.state == "DRIVE_FALLBACK_DISTANCE":
            if elapsed < self.approach_elapsed_sec:
                self.publish_twist(self.drive_speed, 0.0)
            else:
                self.publish_stop()
                self.transition_to("RELEASING_BOTTLE")

        elif self.state == "RELEASING_BOTTLE":
            self.publish_stop()
            if not self.arm_command_sent:
                self.send_arm_command("release")
                self.arm_command_sent = True
            elif self.arm_status == "RELEASE_COMPLETE":
                self.transition_to("BACK_UP_AT_END")

        elif self.state == "BACK_UP_AT_END":
            if elapsed < self.backup_duration_sec:
                self.publish_twist(self.backup_speed, 0.0)
            else:
                self.publish_stop()
                self.transition_to("IDLE")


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
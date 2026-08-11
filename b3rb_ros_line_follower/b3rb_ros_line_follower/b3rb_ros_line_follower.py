# Copyright 2024-2026 NXP
# Copyright 2016 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import rclpy
from rclpy.node import Node
import time
import math
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String
from synapse_msgs.msg import EdgeVectors, ServerCommunication
from rclpy.qos import qos_profile_sensor_data

QOS_PROFILE_DEFAULT = 10
PI = math.pi

# Control bounds
SPEED_MIN = 0.0
SPEED_MAX = 1.0
TURN_MIN = -1.0
TURN_MAX = 1.0

# CONFIGURATION:
# The buggy is driven in manual mode by publishing standard controller Joy messages to /cerebri/in/joy.
# The layout is: msg.axes = [0.0, speed, 0.0, turn]
# - speed: positive for forward, negative for reverse. Range: [-1.0, 1.0]
# - turn: positive for left steer, negative for right steer. Range: [-1.0, 1.0]
# msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1] (Keep buttons set to this pattern for manual override mode)

class LineFollower(Node):
    """
    Core controller Node for the B3RB buggy.
    By default, it publishes a safe drive-straight command on a timer loop.
    Implement logic inside the callbacks to steer, dodge obstacles, detect destinations,
    communicate with the server, and park.
    """
    def __init__(self):
        super().__init__('line_follower')

        # ------------------ Subscriptions ------------------
        
        # 1. Lane Edge Vectors (from edge_vectors_publisher)
        self.subscription_vectors = self.create_subscription(
            EdgeVectors,
            '/edge_vectors',
            self.edge_vectors_callback,
            QOS_PROFILE_DEFAULT)

        # 2. LIDAR Obstacle Scanner
        self.subscription_lidar = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            qos_profile_sensor_data)

        # 3. Server Communication Feedback Loop
        self.subscription_server = self.create_subscription(
            ServerCommunication,
            '/ServerCommunication',
            self.server_communication_callback,
            QOS_PROFILE_DEFAULT)

        # 4. QR Code Detections (from qr_detector)
        self.subscription_qr = self.create_subscription(
            String,
            '/qr_detection',
            self.qr_detection_callback,
            QOS_PROFILE_DEFAULT)

        # 5. Sign Board Detections (from object_recognizer)
        self.subscription_signs = self.create_subscription(
            String,
            '/sign_board_detection',
            self.sign_board_callback,
            QOS_PROFILE_DEFAULT)

        # ------------------ Publishers ------------------
        
        # Publisher to drive/steer the buggy
        self.publisher_joy = self.create_publisher(
            Joy,
            '/cerebri/in/joy',
            QOS_PROFILE_DEFAULT)

        # Publisher to send messages to the Server
        self.publisher_server = self.create_publisher(
            ServerCommunication,
            '/ServerCommunication',
            QOS_PROFILE_DEFAULT)

        # ------------------ State Variables & Timer ------------------
        
        # Default controls: drive straight slowly
        self.target_speed = 0.15
        self.target_turn = 0.0
        self.prev_error = 0.0

        # State variables (You can add your own state flags / state machines here)
        self.obstacle_in_front = False
        self.patient_id = None
        self.hospital_id = None
        self.current_destination = None
        self.target_patient = "PATIENT_1"
        self.mission_completed = False
        
        # Sign and QR tracking
        self.active_sign = None
        self.last_seen_letter = None
        self.sign_timeout = 0
        self.last_qr_sent = None
        self.building_nearby = False
        self.msg_uid_counter = 10
        self.pause_timeout = 0
        self.has_patient = False
        self.sign_directions = {}  # Maps letter→direction from spatially-paired sign detection

        # Server retry logic
        self._last_server_msg = None
        self._server_retry_count = 0
        self._max_server_retries = 5

        # Log throttle counter (for periodic debug prints)
        self._log_counter = 0

        # Timer to publish drive commands at 10Hz
        self.control_timer = self.create_timer(0.1, self.publish_drive_commands)

        self.get_logger().info("Line Follower controller initialized. Waiting for /edge_vectors from vectors node...")

    def publish_drive_commands(self):
        """Timer callback that periodically publishes the current speed and steer command."""
        if self.sign_timeout > 0:
            self.sign_timeout -= 1
        else:
            self.active_sign = None
            self.sign_directions = {}  # Clear paired sign data too

        if self.pause_timeout > 0:
            self.pause_timeout -= 1
            self.target_speed = 0.0
            self.target_turn = 0.0

            if self._last_server_msg:
                # Print waiting status every 5 seconds so terminal shows we're alive
                if self.pause_timeout % 50 == 0:
                    self.get_logger().info(
                        f"⏳ Waiting for server response... "
                        f"(sent: '{self._last_server_msg}', retries: {self._server_retry_count})"
                    )

                # Retry sending to server every 15 seconds
                if self.pause_timeout == 0:
                    self._server_retry_count += 1
                    self.get_logger().warn(
                        f"🔄 Server retry #{self._server_retry_count}: re-sending '{self._last_server_msg}'"
                    )
                    self.send_server_update(self._last_server_msg)
                    # Reset timeout — keep waiting, NEVER auto-resume
                    self.pause_timeout = 150

        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]  # Manual override button configuration
        msg.axes = [0.0, self.target_speed, 0.0, self.target_turn]
        self.publisher_joy.publish(msg)

    def rover_move_manual_mode(self, speed, turn):
        """Helper to immediately set control speed and steering angle."""
        self.target_speed = float(max(min(speed, SPEED_MAX), -SPEED_MAX))
        self.target_turn = float(max(min(turn, TURN_MAX), -TURN_MAX))

    # ------------------ Callback Implementations ------------------

    def edge_vectors_callback(self, message):
        """
        Receives lane boundaries from the camera vector extractor.

        Strategy: Default is GO STRAIGHT (turn = 0). Only apply a small
        correction when the buggy drifts too close to a lane boundary.
        This keeps the steering extensible — signs, obstacles, etc. can
        override self.target_turn independently later.
        """
        width = message.image_width
        if width == 0:
            return
        half_width = width / 2.0

        # Default: go straight at cruise speed
        turn = 0.0
        speed = 0.18

        if message.vector_count == 0:
            # No lines visible — slow down, but keep the last steering correction
            self.target_speed = 0.10
            return

        if message.vector_count >= 2:
            left_x = message.vector_1[1].x
            right_x = message.vector_2[1].x

            # Calculate heading error (average angle)
            # -dy is used because y=0 is at the top (forward in real world)
            dx1 = message.vector_1[0].x - message.vector_1[1].x
            dy1 = message.vector_1[0].y - message.vector_1[1].y
            dx2 = message.vector_2[0].x - message.vector_2[1].x
            dy2 = message.vector_2[0].y - message.vector_2[1].y
            
            angle1 = math.atan2(dx1, -dy1)
            angle2 = math.atan2(dx2, -dy2)
            heading_error = (angle1 + angle2) / 2.0

            # Ensure left < right for centering logic
            if left_x > right_x:
                left_x, right_x = right_x, left_x

            midpoint = (left_x + right_x) / 2.0

            # Cross-track error (how far from center)
            raw_cte = (midpoint - half_width) / half_width

            # Off-tracking compensation for tight curves (swing wide to keep rear wheels in lane)
            # Positive heading_error = Right curve -> We want to swing Left (negative CTE)
            # Negative heading_error = Left curve -> We want to swing Right (positive CTE)
            cte = raw_cte - (heading_error * 0.40)

            # Deadzone: if error is small, don't correct at all
            DEADZONE = 0.02
            if abs(cte) > DEADZONE or abs(heading_error) > 0.05:
                # Aggressive PD gains for tight hairpins and S-curves
                K_cte = 0.90
                K_he = 1.20  # Boosted HE gain to fully utilize the Sliding Window curve angles
                Kd = 0.40
                
                # steering: turn right (negative) if CTE is positive or HE is positive
                turn = -K_cte * cte - K_he * heading_error - Kd * (cte - self.prev_error)
                self.prev_error = cte
            else:
                self.prev_error = 0.0

        elif message.vector_count == 1:
            # Only one boundary visible — steer using estimated center and heading
            line_x = message.vector_1[1].x
            dx1 = message.vector_1[0].x - message.vector_1[1].x
            dy1 = message.vector_1[0].y - message.vector_1[1].y
            heading_error = math.atan2(dx1, -dy1)

            # In our IPM warp, track width is ~50% of the image width.
            track_half_width = width * 0.25

            if line_x < half_width:
                # Visible line is the left line
                estimated_center = line_x + track_half_width
            else:
                # Visible line is the right line
                estimated_center = line_x - track_half_width
            
            raw_cte = (estimated_center - half_width) / half_width
            
            # Off-tracking compensation (slightly stronger here since 1-vector means very sharp curve)
            cte = raw_cte - (heading_error * 0.50)
            
            # Very strong steering correction when only one line is visible in sharp corners
            K_cte = 1.20
            K_he = 0.80
            turn = -K_cte * cte - K_he * heading_error
            self.prev_error = cte

        # Clamp turn angle
        self.target_turn = float(max(min(turn, TURN_MAX), TURN_MIN))
        
        # --- Sign Board Steering Overrides ---
        # Determine which building letter we need to follow
        target_building_letter = None
        if self.target_patient == "PATIENT_1": target_building_letter = 'A'
        elif self.target_patient == "PATIENT_2": target_building_letter = 'B'
        elif self.target_patient == "PATIENT_3": target_building_letter = 'C'
        elif self.current_destination == "HOSPITAL_1": target_building_letter = 'X'
        elif self.current_destination == "HOSPITAL_2": target_building_letter = 'Y'
        elif self.current_destination == "HOSPITAL_3": target_building_letter = 'Z'
        
        # Look up our target letter's direction from the spatially-paired sign detection
        # DECISIVE override: at intersections, lane following gives garbage because
        # lines disappear. Replace steer entirely instead of adding to it.
        if target_building_letter and hasattr(self, 'sign_directions') and self.sign_timeout > 0:
            direction = self.sign_directions.get(target_building_letter)
            if direction == 'Left':
                self.target_turn = 0.70   # Hard left — full override
                self.target_speed = 0.12  # Slow for turn
            elif direction == 'Right':
                self.target_turn = -0.70  # Hard right — full override
                self.target_speed = 0.12
            # 'Straight' → keep lane following steer as-is
        
        # Legacy fallback: unpaired letter + arrow (old format)
        elif self.active_sign in ('Left', 'Right', 'Straight') and self.last_seen_letter == target_building_letter:
            if self.active_sign == 'Left':
                self.target_turn = 0.70
                self.target_speed = 0.12
            elif self.active_sign == 'Right':
                self.target_turn = -0.70
                self.target_speed = 0.12

        # Dynamic Speed Scaling: fast straightaway speed (0.34), but quick braking down to 0.10 on tight hairpins
        # Only apply if not already overridden by sign turn
        if not (target_building_letter and hasattr(self, 'sign_directions') and self.sign_timeout > 0 and 
                self.sign_directions.get(target_building_letter) in ('Left', 'Right')):
            base_speed = 0.34
            min_speed = 0.10
            speed_penalty = abs(self.target_turn) * 0.85
            self.target_speed = float(max(base_speed - speed_penalty, min_speed))

        # --- Slow down near buildings so camera can scan QR codes ---
        if self.building_nearby:
            self.target_speed = min(self.target_speed, 0.15)

        # --- Stop Sign & Pause Timeout (Highest Priority over normal driving) ---
        if self.pause_timeout > 0:
            self.target_speed = 0.0
            self.target_turn = 0.0
            return
        elif self.active_sign == 'Stop' or self.active_sign == 'stop':
            self.target_speed = 0.0

        # --- LIDAR Obstacle Avoidance (Highest Priority — OVERRIDES lane steer) ---
        if getattr(self, 'emergency_stop', False):
            # Critically close! Reverse and steer outward to escape
            self.target_speed = -0.15
            # Reversing left means steering right (-0.5), we use the opposite of our evasion turn
            evasion = getattr(self, 'evasion_turn', 0.60)
            self.target_turn = 0.5 if evasion < 0 else -0.5
        elif getattr(self, 'obstacle_in_front', False):
            # Use dynamic evasion turn based on which lane line is longer
            evasion = getattr(self, 'evasion_turn', 0.60)
            self.target_speed = 0.10
            self.target_turn = float(evasion)

        # Throttled debug log every ~2 seconds (20 callbacks at ~10Hz)
        self._log_counter += 1
        if self._log_counter % 20 == 0:
            zone = 'ZONE' if self.building_nearby else ''
            signs = dict(self.sign_directions) if self.sign_directions else self.active_sign
            self.get_logger().info(
                f'vectors={message.vector_count} | turn={self.target_turn:.3f} | speed={self.target_speed:.2f} | signs={signs} | {zone} | dest={self.current_destination or self.target_patient}')

    def lidar_callback(self, message):
        """Receives LIDAR range measurements, detects obstacles directly in front, and checks if building is nearby."""
        num_readings = len(message.ranges)
        if num_readings > 0:
            if not hasattr(self, 'obstacle_timeout'):
                self.obstacle_timeout = 0
                
            prev_obstacle = self.obstacle_in_front
            
            # Widen the front cone to 120 degrees (+/- 60 degrees) for Follow the Gap
            # This gives peripheral vision to find escape corridors.
            start_idx = int(num_readings * 12/36)
            end_idx = int(num_readings * 24/36)
            front_sector = list(message.ranges[start_idx:end_idx])
            
            # Preprocess: Clean up invalid data and cap at a max range
            max_range = 3.0
            proc_ranges = []
            for r in front_sector:
                if r < 0.05 or math.isinf(r) or math.isnan(r):
                    proc_ranges.append(0.0) # Invalid/too close
                elif r > max_range:
                    proc_ranges.append(max_range)
                else:
                    proc_ranges.append(r)
            
            # Find closest valid point
            valid_dists = [r for r in proc_ranges if r > 0.0]
            if valid_dists:
                min_dist = min(valid_dists)
                min_idx = proc_ranges.index(min_dist)
                
                # Normal avoidance threshold is 0.75m
                if min_dist < 0.75:
                    self.obstacle_in_front = True
                    
                    # Emergency Reverse: way too close, must back up
                    if min_dist < 0.25:
                        if not getattr(self, 'emergency_stop', False):
                            self.get_logger().warn(f"EMERGENCY! Obstacle at {min_dist:.2f}m. Reversing!")
                        self.emergency_stop = True
                        self.obstacle_timeout = 15
                    elif min_dist > 0.60:
                        self.emergency_stop = False

                    if not getattr(self, 'emergency_stop', False):
                        if not prev_obstacle:
                            self.get_logger().warn(f"Obstacle at {min_dist:.2f}m! Follow the Gap engaged.")
                        self.obstacle_timeout = 15  # Commit to dodging for 1.5s
                        
                        # --- FOLLOW THE GAP (FTG) ALGORITHM ---
                        deg_per_idx = 360.0 / num_readings
                        
                        # 1. Safety Bubble: Set everything within a safe radius to 0
                        # 0.30m is the physical safety radius (half buggy width + margin)
                        bubble_radius_deg = math.degrees(math.atan2(0.30, min_dist))
                        bubble_radius = int(bubble_radius_deg / deg_per_idx)
                        
                        start_bubble = max(0, min_idx - bubble_radius)
                        end_bubble = min(len(proc_ranges), min_idx + bubble_radius + 1)
                        for i in range(start_bubble, end_bubble):
                            proc_ranges[i] = 0.0
                            
                        # 2. Find Max Gap (longest consecutive non-zero elements)
                        max_gap_start, max_gap_len = -1, 0
                        curr_start, curr_len = -1, 0
                        
                        for i in range(len(proc_ranges)):
                            if proc_ranges[i] > 0.0:
                                if curr_len == 0:
                                    curr_start = i
                                curr_len += 1
                            else:
                                if curr_len > max_gap_len:
                                    max_gap_len, max_gap_start = curr_len, curr_start
                                curr_len = 0
                                
                        if curr_len > max_gap_len:
                            max_gap_len, max_gap_start = curr_len, curr_start
                            
                        # 3. Find Best Point & Actuate
                        if max_gap_len > 0:
                            # Aim for the center of the largest gap
                            best_idx = max_gap_start + max_gap_len // 2
                            mid_idx = len(proc_ranges) / 2.0
                            
                            # Convert index offset to steering angle
                            angle_deg = (best_idx - mid_idx) * deg_per_idx
                            
                            # Map +/- 60 degrees to +/- 1.0 steering
                            target_evasion_turn = angle_deg / 60.0
                            
                            # Boost turn aggressively if obstacle is very close
                            scale = 1.0 + (0.75 - min_dist) * 1.5
                            
                            self.evasion_turn = max(-1.0, min(1.0, target_evasion_turn * scale))
                        else:
                            # Completely blocked! Default to spinning away from the closest point
                            self.evasion_turn = 1.0 if min_idx < len(proc_ranges)/2 else -1.0
                            
                else:
                    self.emergency_stop = False
            
            # If no obstacle is in the front cone, but we are currently dodging, keep dodging!
            if getattr(self, 'obstacle_timeout', 0) > 0:
                self.obstacle_timeout -= 1
                self.obstacle_in_front = True
            else:
                self.obstacle_in_front = False
            
            if not valid_dists:
                self.emergency_stop = False

            # Check side sectors (~90 deg Left and ~270 deg Right) for building proximity
            # Uses a debounce counter to prevent false triggers from sign board pillars
            left_sector = message.ranges[int(num_readings * 3/16): int(num_readings * 5/16)]
            right_sector = message.ranges[int(num_readings * 11/16): int(num_readings * 13/16)]
            side_valid = [r for r in (list(left_sector) + list(right_sector)) if r > 0.05 and not math.isinf(r) and not math.isnan(r)]
            
            # Initialize debounce counter if not present
            if not hasattr(self, '_zone_debounce'):
                self._zone_debounce = 0
            
            # Buildings are big structures — require close range (< 1.5m) AND
            # multiple consecutive readings in that range (debounce) to filter out
            # thin sign board pillars that only register for 1-2 frames
            if side_valid and min(side_valid) < 1.5:
                # Count how many readings in this scan are close (buildings have MANY close readings)
                close_count = sum(1 for r in side_valid if r < 1.5)
                if close_count >= 5:  # At least 5 LIDAR rays hitting nearby = big structure
                    self._zone_debounce = min(self._zone_debounce + 1, 10)
                else:
                    self._zone_debounce = max(self._zone_debounce - 1, 0)
            else:
                self._zone_debounce = max(self._zone_debounce - 1, 0)
            
            prev_building = self.building_nearby
            # Require 3 consecutive positive readings to enter zone (~0.3s)
            if self._zone_debounce >= 3:
                self.building_nearby = True
                if not prev_building:
                    self.get_logger().info(f"Entering building zone (side LIDAR: {min(side_valid):.2f}m). Slowing down for QR scan.")
            elif self._zone_debounce == 0:
                self.building_nearby = False
                if prev_building:
                    self.get_logger().info("Exited building zone.")

    def server_communication_callback(self, message):
        """Receives coordination commands from the server and performs required NXP Cup handshake."""
        if message.dest == 1:
            self.get_logger().info(f"Received Server Message [uid={message.uid}, ack={message.ack}]: {message.msg}")
            if message.ack == 0:
                # Instantly send matching ack=1 packet to confirm receipt of new mission target
                self.send_server_ack(message.uid)
                if message.msg != "":
                    # Handle INVALID response (sent message outside building zone)
                    if "INVALID" in message.msg:
                        self.get_logger().warn(f"⚠️ Server rejected our message: {message.msg}. Re-approach building.")
                        self.last_qr_sent = None  # Allow re-scanning
                        self.pause_timeout = 0    # Resume driving to re-approach
                        self._last_server_msg = None
                        self._server_retry_count = 0
                        return

                    # Valid response — clear retry state
                    self._last_server_msg = None
                    self._server_retry_count = 0
                    # Reset last_qr_sent so the buggy can re-detect locations in future rounds
                    self.last_qr_sent = None
                    if "HOSPITAL" in message.msg:
                        self.current_destination = message.msg.strip()
                        self.target_patient = None
                        self.get_logger().info(f"🏥 New Target Hospital confirmed: {self.current_destination}")
                    elif "PATIENT" in message.msg:
                        self.target_patient = message.msg.strip()
                        self.current_destination = None
                        self.get_logger().info(f"🚑 New Target Patient confirmed: {self.target_patient}")
                    elif "PARK" in message.msg:
                        self.mission_completed = True
                        self.get_logger().info("🅿️ Mission complete! Proceeding to parking area.")
                    # Release pause after a brief 1-second hold so buggy proceeds to destination
                    self.pause_timeout = min(self.pause_timeout, 10)

    def send_server_ack(self, uid):
        """Sends immediate acknowledgment packet to the server."""
        server_msg = ServerCommunication()
        server_msg.src = 1       # Source component: Buggy-1
        server_msg.dest = 2      # Destination component: Server-2
        server_msg.uid = uid
        server_msg.ack = 1
        server_msg.msg = ""
        self.publisher_server.publish(server_msg)

    def send_server_update(self, text_msg):
        """Sends QR code or status updates to the server with rolling sequence tracker."""
        self.msg_uid_counter = (self.msg_uid_counter + 1) % 256
        server_msg = ServerCommunication()
        server_msg.src = 1       # Source component: Buggy-1
        server_msg.dest = 2      # Destination component: Server-2
        server_msg.uid = self.msg_uid_counter
        server_msg.ack = 0
        server_msg.msg = text_msg
        self.publisher_server.publish(server_msg)

    @staticmethod
    def _extract_location(qr_text):
        """Extract location name from QR format '{LOC: PATIENT_1}' → 'PATIENT_1'."""
        text = qr_text.strip()
        if text.startswith('{') and text.endswith('}'):
            # Remove braces and split on ':'
            inner = text[1:-1].strip()
            if ':' in inner:
                return inner.split(':', 1)[1].strip()
        return text  # Already plain text, return as-is

    def qr_detection_callback(self, message):
        """Receives scanned QR codes and reports to server with NXP Cup logic (filtering decoys & verifying target)."""
        qr_raw = message.data.strip()
        if qr_raw == "":
            return

        # Extract the actual location name: "{LOC: PATIENT_1}" → "PATIENT_1"
        location = self._extract_location(qr_raw)

        if location == self.last_qr_sent:
            return  # Already processed this one

        self.get_logger().info(f"QR scanned: '{qr_raw}' → location: '{location}'")

        # 1. Ignore decoy / fake hospitals completely!
        if "FAKE" in location:
            self.get_logger().info(f"Ignoring decoy building: {location}")
            return

        # 2. Patient Building (PATIENT_1, PATIENT_2, PATIENT_3)
        if "PATIENT" in location:
            if not self.has_patient:
                if self.target_patient is None or self.target_patient == location:
                    self.get_logger().info(f"✅ Found target patient! Stopping & sending '{location}' to server.")
                    self._last_server_msg = location
                    self._server_retry_count = 0
                    self.send_server_update(location)
                    self.last_qr_sent = location
                    self.has_patient = True
                    # Stop buggy for up to 15 seconds while awaiting hospital assignment
                    # (retry logic in publish_drive_commands will re-send if no response)
                    self.pause_timeout = 150
                else:
                    self.get_logger().info(f"Saw {location}, but target is {self.target_patient}. Skipping.")

        # 3. Hospital Building (HOSPITAL_1, HOSPITAL_2, HOSPITAL_3)
        elif "HOSPITAL" in location:
            # ONLY stop and send if it matches our assigned hospital destination
            if self.current_destination is not None and self.current_destination == location:
                self.get_logger().info(f"✅ Reached assigned hospital! Stopping & sending '{location}' to server.")
                self._last_server_msg = location
                self._server_retry_count = 0
                self.send_server_update(location)
                self.last_qr_sent = location
                self.has_patient = False
                self.current_destination = None
                # Stop buggy for up to 15 seconds while awaiting next assignment
                self.pause_timeout = 150
            else:
                self.get_logger().info(f"Saw {location}, but assigned destination is {self.current_destination}. Skipping.")

    def sign_board_callback(self, message):
        """Receives traffic sign boards and triggers steering override.
        
        The object recognizer sends paired results like 'A:Left B:Right X:Straight'.
        We parse these into a dict mapping letter→direction so we can look up
        the correct arrow for our target building.
        """
        raw_msg = message.data.strip()
        if raw_msg == "":
            return
        
        self.get_logger().info(f"Sign Board Detection: {raw_msg}")
        
        labels = raw_msg.split()
        for token in labels:
            if ':' in token:
                # Paired format: "A:Left"
                letter, direction = token.split(':', 1)
                if letter in ('A', 'B', 'C', 'X', 'Y', 'Z') and direction in ('Left', 'Right', 'Straight'):
                    # Store this specific letter→direction mapping
                    if not hasattr(self, 'sign_directions'):
                        self.sign_directions = {}
                    self.sign_directions[letter] = direction
                    self.sign_timeout = 40  # Active for ~4 seconds at 10Hz
            else:
                # Fallback: unpaired labels (legacy format)
                if token in ('A', 'B', 'C', 'X', 'Y', 'Z'):
                    self.last_seen_letter = token
                elif token in ('Left', 'Right', 'Straight'):
                    self.active_sign = token
                    self.sign_timeout = 40

def main(args=None):
    rclpy.init(args=args)
    node = LineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

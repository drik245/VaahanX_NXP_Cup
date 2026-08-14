# Copyright 2024-2026 NXP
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
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np
import os

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

class ObjectRecognizer(Node):
    """
    ROS 2 Node that processes raw camera images to recognize traffic sign boards.
    It publishes the detected sign type/labels on the `/sign_board_detection` topic.
    """
    def __init__(self):
        super().__init__('object_recognizer')

        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10)

        # Publisher for sign board detection results.
        self.publisher_sign = self.create_publisher(
            String,
            '/sign_board_detection',
            10)

        self.yolo_model = None

        dir_path = os.path.dirname(os.path.abspath(__file__))
        
        # 1. Try loading trained YOLOv8 model
        yolo_candidates = [
            os.path.join(dir_path, 'signboard_yolov8n_best.pt'),
            os.path.join(dir_path, 'best.pt'),
            os.path.join(dir_path, 'best.onnx')
        ]
        
        if YOLO is not None:
            model_loaded = False
            for path in yolo_candidates:
                if os.path.exists(path):
                    try:
                        self.yolo_model = YOLO(path)
                        self.get_logger().info(f"Successfully loaded YOLOv8 model from {path}")
                        model_loaded = True
                        break
                    except Exception as e:
                        self.get_logger().error(f"Failed to load YOLOv8 model from {path}: {e}")
            if not model_loaded:
                self.get_logger().warn(f"No best.pt or best.onnx found in {yolo_candidates}. Waiting for model file...")
        else:
            self.get_logger().warn("Ultralytics library not installed (pip install ultralytics).")

        self._frame_count = 0
        self._frames_since_sign = 0

        # --- Sign detection voting buffer (mitigates Left↔Right confusion) ---
        self._sign_vote_buffer = []
        self._sign_vote_size = 2  # Require 2 consistent readings before publishing

        self.get_logger().info("Object Recognizer Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to classify traffic signs."""
        self._frame_count += 1

        if self._frame_count % 2 != 0:
            return
        
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            if self._frame_count % 50 == 0:
                self.get_logger().warn('Failed to decode camera image!')
            return

        # Periodic heartbeat so we know the node is alive
        if self._frame_count % 100 == 0:
            self.get_logger().info(f"[heartbeat] Processed {self._frame_count} frames so far.")

        sign_detected = self.classify_sign(image)

        if sign_detected is not None and sign_detected.strip() != "":
            msg = String()
            msg.data = sign_detected.strip()
            self.publisher_sign.publish(msg)
            self.get_logger().info(f"Detected Sign Board: {sign_detected}")

    def classify_sign(self, image):
        """
        Classify traffic sign boards using trained YOLOv8 model.
        
        Sign board layout (from Gazebo):
        ┌─────┬─────┬─────┬─────┬─────┬─────┐
        │  A  │  B  │  C  │  X  │  Y  │  Z  │  ← Letters (top row)
        │  ←  │  ←  │  ↑  │  ↑  │  →  │  →  │  ← Arrows (bottom row)
        └─────┴─────┴─────┴─────┴─────┴─────┘
        
        6 columns on a green board. Letters on top, arrows directly below.
        We detect each box with YOLO, then pair by column (x-coordinate proximity)
        with the constraint that letters must be ABOVE arrows (lower y-value).
        
        Returns a string of "LETTER:DIRECTION" pairs, e.g. "A:Left B:Right X:Straight"
        """
        self._frames_since_sign += 1
        if self._frames_since_sign > 10:
            self._sign_vote_buffer = []

        # --- Method 1: YOLOv8 Real-Time Inference ---
        if self.yolo_model is not None:
            try:
                # High confidence for the highly-trained model
                results = self.yolo_model.predict(image, verbose=False, conf=0.60, imgsz=640)
                
                if len(results) > 0 and len(results[0].boxes) > 0:
                    self._frames_since_sign = 0
                    num_boxes = len(results[0].boxes)
                    img_h, img_w = image.shape[:2]
                    img_area = img_h * img_w
                    
                    # Log raw detections periodically for debugging
                    if self._frame_count % 50 == 0:
                        raw_labels = []
                        for box in results[0].boxes:
                            cid = int(box.cls[0])
                            conf = float(box.conf[0])
                            label = results[0].names[cid]
                            raw_labels.append(f"{label}({conf:.2f})")
                        self.get_logger().info(f"[debug] Raw YOLO: {num_boxes} boxes → {raw_labels}")
                    
                    # Separate detections into letters and arrows
                    # Store (x_center, y_center, label, confidence, box_width) for spatial pairing
                    letters = []
                    arrows = []
                    
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = box.xyxy[0]
                        box_w = float(x2 - x1)
                        box_h = float(y2 - y1)
                        box_area = box_w * box_h
                        if box_area < (img_area * 0.001):  # lowered from 0.003
                            continue  # Too small, likely noise
                        
                        class_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = results[0].names[class_id]
                        x_center = float((x1 + x2) / 2.0)
                        y_center = float((y1 + y2) / 2.0)
                        
                        if label in ('A', 'B', 'C', 'X', 'Y', 'Z'):
                            letters.append((x_center, y_center, label, conf, box_w))
                        elif label in ('Left', 'Right', 'Straight'):
                            arrows.append((x_center, y_center, label, conf, box_w))
                    
                    if not letters and not arrows:
                        return None
                    
                    # --- Column-based spatial pairing ---
                    # The sign board has 6 evenly-spaced columns.
                    # Each letter sits ABOVE its arrow in the same column.
                    # Pairing rules:
                    #   1. Letter y_center must be ABOVE (smaller) arrow y_center
                    #   2. x-distance must be within 1 column width (~avg box width)
                    #   3. Pick closest valid arrow for each letter
                    
                    # Estimate column width from detected boxes
                    all_widths = [w for _, _, _, _, w in letters + arrows]
                    avg_col_width = (sum(all_widths) / len(all_widths)) * 1.5 if all_widths else img_w * 0.15
                    
                    pairs = {}  # letter → direction
                    letters_sorted = sorted(letters, key=lambda t: t[0])
                    
                    if linear_sum_assignment is not None and arrows:
                        cost_matrix = []
                        for lx, ly, letter, l_conf, l_w in letters_sorted:
                            row = []
                            for ax, ay, arrow, a_conf, a_w in arrows:
                                if ay <= ly:
                                    row.append(float('inf'))
                                else:
                                    x_dist = abs(lx - ax)
                                    if x_dist > avg_col_width:
                                        row.append(float('inf'))
                                    else:
                                        row.append(x_dist)
                            cost_matrix.append(row)
                        
                        if cost_matrix:
                            row_ind, col_ind = linear_sum_assignment(cost_matrix)
                            for r, c in zip(row_ind, col_ind):
                                if cost_matrix[r][c] < avg_col_width:
                                    pairs[letters_sorted[r][2]] = arrows[c][2]
                    else:
                        used_arrows = set()
                        for lx, ly, letter, l_conf, l_w in letters_sorted:
                            best_arrow = None
                            best_dist = float('inf')
                            
                            for i, (ax, ay, arrow, a_conf, a_w) in enumerate(arrows):
                                if i in used_arrows:
                                    continue
                                
                                # Rule 1: Arrow must be BELOW the letter (higher y)
                                if ay <= ly:
                                    continue
                                
                                # Rule 2: x-distance within column width
                                x_dist = abs(lx - ax)
                                if x_dist > avg_col_width:
                                    continue
                                
                                # Pick the closest valid arrow
                                if x_dist < best_dist:
                                    best_dist = x_dist
                                    best_arrow = (i, arrow, a_conf)
                            
                            if best_arrow is not None:
                                used_arrows.add(best_arrow[0])
                                pairs[letter] = best_arrow[1]
                    
                    if pairs:
                        # --- Voting buffer to filter transient misdetections ---
                        self._sign_vote_buffer.append(pairs.copy())
                        if len(self._sign_vote_buffer) > self._sign_vote_size:
                            self._sign_vote_buffer.pop(0)
                        
                        # Check if we have enough consistent votes
                        if len(self._sign_vote_buffer) >= self._sign_vote_size:
                            # For each letter, check if all recent votes agree on its direction
                            confirmed = {}
                            for letter in pairs:
                                votes = [buf.get(letter) for buf in self._sign_vote_buffer if letter in buf]
                                if len(votes) >= self._sign_vote_size and len(set(votes)) == 1:
                                    confirmed[letter] = votes[0]
                            
                            if confirmed:
                                result = " ".join(f"{k}:{v}" for k, v in sorted(confirmed.items()))
                                return result
                        
                        return None
                    
                    return None
                        
            except Exception as e:
                self.get_logger().warn(f"YOLO inference error: {e}")



        return None

def main(args=None):
    rclpy.init(args=args)
    node = ObjectRecognizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

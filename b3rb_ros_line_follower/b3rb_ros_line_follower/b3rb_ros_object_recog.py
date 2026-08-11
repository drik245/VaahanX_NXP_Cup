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

# HINT: TensorFlow/Keras can be heavy and might not be installed by default.
# We wrap the import in a try-except block so the node runs even if TensorFlow is missing.
# Install it using: pip install tensorflow
try:
    import tensorflow as tf
except ImportError:
    tf = None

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
        self.keras_model = None

        dir_path = os.path.dirname(os.path.abspath(__file__))
        src_path = os.path.expanduser('~/cognipilot/cranium/src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower/best.pt')
        dl_path = os.path.expanduser('~/Downloads/best.pt')
        
        # 1. Try loading trained YOLOv8 model (best.pt or best.onnx)
        yolo_candidates = [
            os.path.join(dir_path, 'best.pt'),
            src_path,
            dl_path,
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

        # 2. Fallback to Keras model.h5 if YOLO is not present
        if self.yolo_model is None and tf is not None:
            keras_path = os.path.join(dir_path, 'model.h5')
            if os.path.exists(keras_path):
                try:
                    self.keras_model = tf.keras.models.load_model(keras_path)
                    self.get_logger().info(f"Loaded Keras model from {keras_path}")
                except Exception as e:
                    self.get_logger().error(f"Failed to load Keras model: {e}")

        self._frame_count = 0

        # --- Sign detection voting buffer (mitigates Left↔Right confusion) ---
        self._sign_vote_buffer = []
        self._sign_vote_size = 2  # Require 2 consistent readings before publishing

        self.get_logger().info("Object Recognizer Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to classify traffic signs."""
        self._frame_count += 1

        # Frame skipping: run YOLO every 3rd frame for performance
        if self._frame_count % 3 != 0:
            return
        
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            if self._frame_count % 50 == 0:
                self.get_logger().warn("Failed to decode camera image!")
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
        # --- Method 1: YOLOv8 Real-Time Inference ---
        if self.yolo_model is not None:
            try:
                # Lower conf for Gazebo-rendered signs (they can be blurry at distance)
                # Use higher conf for arrows (0.45) to mitigate Left↔Right confusion
                results = self.yolo_model.predict(image, verbose=False, conf=0.35)
                
                if len(results) > 0 and len(results[0].boxes) > 0:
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
                        if box_area < (img_area * 0.003):
                            continue  # Too small, likely noise
                        
                        class_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = results[0].names[class_id]
                        x_center = float((x1 + x2) / 2.0)
                        y_center = float((y1 + y2) / 2.0)
                        
                        if label in ('A', 'B', 'C', 'X', 'Y', 'Z'):
                            letters.append((x_center, y_center, label, conf, box_w))
                        elif label in ('Left', 'Right', 'Straight'):
                            # Require higher confidence for arrows to reduce Left↔Right confusion
                            if conf >= 0.45:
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
                    used_arrows = set()
                    
                    # Sort letters left-to-right for consistent column ordering
                    letters_sorted = sorted(letters, key=lambda t: t[0])
                    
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
                        
                        # Not enough votes yet — return raw pairs anyway for initial detection
                        # (the line_follower sign_timeout will hold them long enough to accumulate votes)
                        result = " ".join(f"{k}:{v}" for k, v in sorted(pairs.items()))
                        return result
                    
                    # Fallback: if we only saw letters or only saw arrows, return them
                    fallback = []
                    for _, _, label, _, _ in letters:
                        fallback.append(label)
                    for _, _, label, _, _ in arrows:
                        fallback.append(label)
                    if fallback:
                        return " ".join(fallback)
                        
            except Exception as e:
                self.get_logger().warn(f"YOLO inference error: {e}")

        # --- Method 2: Keras Model Fallback ---
        if self.keras_model is not None:
            try:
                resized_image = cv2.resize(image, (150, 150))
                image_array = np.expand_dims(resized_image, axis=0) / 255.0
                predictions = self.keras_model.predict(image_array, verbose=0)
                class_idx = np.argmax(predictions[0])
                # Return index as string if class names aren't mapped
                return f"CLASS_{class_idx}"
            except Exception as e:
                self.get_logger().debug(f"Keras inference failed: {e}")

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

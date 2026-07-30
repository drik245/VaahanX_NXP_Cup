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

        self.get_logger().info("Object Recognizer Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to classify traffic signs."""
        self._frame_count += 1
        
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
        
        Each sign board shows 6 columns: A B C X Y Z, each with an arrow underneath.
        The YOLO model detects individual bounding boxes for each letter and arrow.
        We pair them by x-coordinate proximity (letter + arrow in the same column).
        
        Returns a string of "LETTER:DIRECTION" pairs, e.g. "A:Left B:Right X:Straight"
        """
        # --- Method 1: YOLOv8 Real-Time Inference ---
        if self.yolo_model is not None:
            try:
                # Lower conf for Gazebo-rendered signs (they can be blurry at distance)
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
                    
                    # Separate detections into letters and arrows, storing their x-center
                    letters = []  # [(x_center, label), ...]
                    arrows = []   # [(x_center, label), ...]
                    
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = box.xyxy[0]
                        box_area = float((x2 - x1) * (y2 - y1))
                        if box_area < (img_area * 0.003):
                            continue  # Too small, likely noise
                        
                        class_id = int(box.cls[0])
                        label = results[0].names[class_id]
                        x_center = float((x1 + x2) / 2.0)
                        
                        if label in ('A', 'B', 'C', 'X', 'Y', 'Z'):
                            letters.append((x_center, label))
                        elif label in ('Left', 'Right', 'Straight'):
                            arrows.append((x_center, label))
                    
                    if not letters and not arrows:
                        return None
                    
                    # Pair each letter with the nearest arrow by x-coordinate
                    # (they are in the same column on the sign board)
                    pairs = []
                    used_arrows = set()
                    for lx, letter in letters:
                        best_arrow = None
                        best_dist = float('inf')
                        for i, (ax, arrow) in enumerate(arrows):
                            if i not in used_arrows:
                                dist = abs(lx - ax)
                                if dist < best_dist:
                                    best_dist = dist
                                    best_arrow = (i, arrow)
                        if best_arrow is not None:
                            used_arrows.add(best_arrow[0])
                            pairs.append(f"{letter}:{best_arrow[1]}")
                    
                    if pairs:
                        return " ".join(pairs)
                    
                    # Fallback: if we only saw letters or only saw arrows, return them
                    fallback = []
                    for _, label in letters:
                        fallback.append(label)
                    for _, label in arrows:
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

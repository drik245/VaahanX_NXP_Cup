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

try:
    from pyzbar import pyzbar
except ImportError:
    pyzbar = None

class QRDetector(Node):
    """
    ROS 2 Node that processes raw camera images to scan for QR codes.
    It publishes the detected QR code payload on the `/qr_detection` topic.
    """
    def __init__(self):
        super().__init__('qr_detector')

        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10)

        # Publisher for QR code detection results.
        self.publisher_qr = self.create_publisher(
            String,
            '/qr_detection',
            10)

        # Persistent OpenCV QR Detector instance
        self.detector = cv2.QRCodeDetector()

        self.get_logger().info("QR Detector Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to detect QR codes."""
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        qr_data = self.detect_qr_code(image)

        if qr_data is not None and qr_data.strip() != "":
            # Publish the decoded QR payload
            msg = String()
            msg.data = qr_data.strip()
            self.publisher_qr.publish(msg)
            self.get_logger().info(f"Published QR Data: {qr_data}")

    def detect_qr_code(self, image):
        """
        Detect and decode QR code in the image using multi-pass preprocessing.
        """
        # --- Method 1: Using Pyzbar (if installed, super fast & robust) ---
        if pyzbar is not None:
            try:
                decoded_objects = pyzbar.decode(image)
                for obj in decoded_objects:
                    data = obj.data.decode('utf-8')
                    if data:
                        return data
            except Exception:
                pass

        # --- Method 2: OpenCV Built-in QR Detector with Multi-Pass ---
        try:
            # Pass A: Raw BGR
            data, bbox, _ = self.detector.detectAndDecode(image)
            if bbox is not None and data != "":
                return data

            # Pass B: Grayscale (removes color noise, 5x faster)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            data, bbox, _ = self.detector.detectAndDecode(gray)
            if bbox is not None and data != "":
                return data

            # Pass C: Histogram Equalization (handles shadow / bright sunlight in Gazebo)
            equalized = cv2.equalizeHist(gray)
            data, bbox, _ = self.detector.detectAndDecode(equalized)
            if bbox is not None and data != "":
                return data
        except Exception as e:
            self.get_logger().debug(f"OpenCV QR Detection failed: {e}")

        return None

def main(args=None):
    rclpy.init(args=args)
    node = QRDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

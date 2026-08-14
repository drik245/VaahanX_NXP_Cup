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

        self._last_published_qr = None
        self._last_qr_publish_time = None

        self.get_logger().info("QR Detector Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to detect QR codes."""
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image is None:
            self.get_logger().warn('Failed to decode camera image')
            return

        qr_data = self.detect_qr_code(image)

        if qr_data is not None and qr_data.strip() != '':
            now = self.get_clock().now()
            time_since_last = float('inf')
            if self._last_qr_publish_time is not None:
                time_since_last = (now - self._last_qr_publish_time).nanoseconds / 1e9
            
            if qr_data.strip() != self._last_published_qr or time_since_last > 2.0:
                msg = String()
                msg.data = qr_data.strip()
                self.publisher_qr.publish(msg)
                self.get_logger().info(f'Published QR Data: {qr_data}')
                self._last_published_qr = qr_data.strip()
                self._last_qr_publish_time = now

    def detect_qr_code(self, image):
        """
        Detect and decode QR code in the image using multi-pass preprocessing.
        """
        img_h, img_w = image.shape[:2]

        # --- Method 1: Using Pyzbar (if installed, super fast & robust) ---
        if pyzbar is not None:
            try:
                min_qr_area = (img_h * img_w) * 0.01  # At least 1% of image area

                # Pass 1a: Full image
                decoded_objects = pyzbar.decode(image)
                for obj in decoded_objects:
                    if hasattr(obj, 'rect') and (obj.rect.width * obj.rect.height) < min_qr_area:
                        continue  # Too small/distant, skip
                    data = obj.data.decode('utf-8')
                    if data:
                        return data

                # Pass 1b: Center crop x3 upscale (catches small/distant QR codes)
                cy, cx = img_h // 2, img_w // 2
                crop = image[cy - img_h//4: cy + img_h//4, cx - img_w//4: cx + img_w//4]
                zoomed = cv2.resize(crop, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
                decoded_objects = pyzbar.decode(zoomed)
                for obj in decoded_objects:
                    if hasattr(obj, 'rect') and (obj.rect.width * obj.rect.height) < min_qr_area:
                        continue  # Too small/distant, skip
                    data = obj.data.decode('utf-8')
                    if data:
                        return data

                # Pass 1c: Grayscale
                gray_pyz = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                decoded_objects = pyzbar.decode(gray_pyz)
                for obj in decoded_objects:
                    if hasattr(obj, 'rect') and (obj.rect.width * obj.rect.height) < min_qr_area:
                        continue  # Too small/distant, skip
                    data = obj.data.decode('utf-8')
                    if data:
                        return data

            except Exception as e:
                self.get_logger().debug(f'pyzbar decode error: {e}')

        # --- Method 2: OpenCV Built-in QR Detector with Multi-Pass ---
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Pass A: Raw BGR
            data, bbox, _ = self.detector.detectAndDecode(image)
            if bbox is not None and data != "":
                return data

            # Pass B: Grayscale
            data, bbox, _ = self.detector.detectAndDecode(gray)
            if bbox is not None and data != "":
                return data

            # Pass C: Histogram Equalization (handles shadow / bright sunlight in Gazebo)
            equalized = cv2.equalizeHist(gray)
            data, bbox, _ = self.detector.detectAndDecode(equalized)
            if bbox is not None and data != "":
                return data

            # Pass D: Center crop + 3x upscale (small QR codes at a distance)
            cy, cx = img_h // 2, img_w // 2
            crop = gray[cy - img_h//4: cy + img_h//4, cx - img_w//4: cx + img_w//4]
            zoomed = cv2.resize(crop, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
            data, bbox, _ = self.detector.detectAndDecode(zoomed)
            if bbox is not None and data != "":
                return data

            # Pass E: Sharpened image (helps with slightly blurry/motion frames)
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharpened = cv2.filter2D(gray, -1, kernel)
            data, bbox, _ = self.detector.detectAndDecode(sharpened)
            if bbox is not None and data != "":
                return data

            # Pass F: Adaptive thresholding (handles uneven lighting)
            adaptive = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
            data, bbox, _ = self.detector.detectAndDecode(adaptive)
            if bbox is not None and data != "":
                return data

            # Pass G: Inverted (some QR codes render as white-on-dark in Gazebo)
            inverted = cv2.bitwise_not(gray)
            data, bbox, _ = self.detector.detectAndDecode(inverted)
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

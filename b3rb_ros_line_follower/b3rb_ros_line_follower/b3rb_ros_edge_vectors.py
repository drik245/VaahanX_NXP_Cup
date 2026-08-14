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
from sensor_msgs.msg import CompressedImage
import numpy as np
import cv2
import math
from synapse_msgs.msg import EdgeVectors

QOS_PROFILE_DEFAULT = 10
PI = math.pi

GREEN_COLOR = (0, 255, 0)

# HINT: You can adjust what percentage of the image from the bottom is analyzed.
# Lower portions are closer to the buggy, while upper portions see further ahead.

class EdgeVectorsPublisher(Node):
    """
    ROS 2 Node that processes raw camera images to detect the lane edges (left/right bounds).
    It publishes the detected boundaries as synapse_msgs/EdgeVectors.
    """
    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            QOS_PROFILE_DEFAULT)

        # Publisher for edge vectors.
        self.publisher_edge_vectors = self.create_publisher(
            EdgeVectors,
            '/edge_vectors',
            QOS_PROFILE_DEFAULT)

        # Publisher for thresh image (for debugging thresholding/segmentation).
        self.publisher_thresh_image = self.create_publisher(
            CompressedImage,
            "/debug_images/thresh_image",
            QOS_PROFILE_DEFAULT)

        # Publisher for vector image (for debugging vector drawing).
        self.publisher_vector_image = self.create_publisher(
            CompressedImage,
            "/debug_images/vector_image",
            QOS_PROFILE_DEFAULT)

        self.image_height = 0
        self.image_width = 0

        # Temporal slope tracking
        self.last_left_slope = None
        self.last_right_slope = None
        self.left_reject_count = 0
        self.right_reject_count = 0
        self._left_empty_count = 0
        self._right_empty_count = 0
        self._frame_count = 0
        self._last_vectors_msg = None

    def publish_debug_image(self, publisher, image):
        """Helper function to publish OpenCV debug images to ROS topics."""
        message = CompressedImage()
        message.header.stamp = self.get_clock().now().to_msg()
        _, encoded_data = cv2.imencode('.jpg', image)
        message.format = "jpeg"
        message.data = encoded_data.tobytes()
        publisher.publish(message)

    def compute_vectors_from_image(self, image, thresh):
        """
        Analyzes the top-down binary threshold image using a Sliding Window Search.
        """
        img_h, img_w = thresh.shape[:2]
        
        # 1. Histogram from bottom 2/3rds (closest to buggy, most reliable)
        bottom_two_thirds = thresh[img_h // 3:, :]
        histogram = np.sum(bottom_two_thirds, axis=0)
        midpoint = img_w // 2
        
        leftx_current = np.argmax(histogram[:midpoint]) if np.max(histogram[:midpoint]) > 2000 else -1
        rightx_current = (np.argmax(histogram[midpoint:]) + midpoint) if np.max(histogram[midpoint:]) > 2000 else -1

        # Sliding Window Hyperparameters
        nwindows = 12
        margin = 120
        minpix = 5
        window_height = img_h // nwindows
        # Don't search above the top 40% of the image — noisy/far-away detections
        max_search_y = int(img_h * 0.40)

        # Identify x and y positions of all nonzero pixels in the image
        nonzero = thresh.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        
        left_points = []
        right_points = []

        # Step through the windows one by one (bottom to top)
        for window in range(nwindows):
            win_y_low = img_h - (window + 1) * window_height
            win_y_high = img_h - window * window_height
            win_y_mid = (win_y_low + win_y_high) // 2
            
            if win_y_low < max_search_y:
                break
            
            # --- LEFT WINDOW ---
            if leftx_current >= 0:
                win_xleft_low = max(0, leftx_current - margin)
                win_xleft_high = min(img_w, leftx_current + margin)
                
                cv2.rectangle(image, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 2)
                
                good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                                (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
                
                if len(good_left_inds) > minpix:
                    leftx_current = int(np.mean(nonzerox[good_left_inds]))
                    left_points.append([leftx_current, win_y_mid])
                elif len(left_points) >= 3:
                    # Fix 4: Polynomial Prediction (Lost line, extrapolate from history)
                    ys = [p[1] for p in left_points]
                    xs = [p[0] for p in left_points]
                    try:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter('error', np.RankWarning)
                            poly = np.polyfit(ys, xs, 2)
                            pred_x = int(np.polyval(poly, win_y_mid))
                            if -margin <= pred_x <= img_w - 1 + margin:
                                leftx_current = max(0, min(img_w - 1, pred_x))
                    except (np.RankWarning, Exception):
                        pass

            # --- RIGHT WINDOW ---
            if rightx_current >= 0:
                win_xright_low = max(0, rightx_current - margin)
                win_xright_high = min(img_w, rightx_current + margin)
                
                cv2.rectangle(image, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 0, 255), 2) 
                
                good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                                (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
                
                if len(good_right_inds) > minpix:
                    rightx_current = int(np.mean(nonzerox[good_right_inds]))
                    right_points.append([rightx_current, win_y_mid])
                elif len(right_points) >= 3:
                    # Fix 4: Polynomial Prediction (Lost line, extrapolate from history)
                    ys = [p[1] for p in right_points]
                    xs = [p[0] for p in right_points]
                    try:
                        import warnings
                        with warnings.catch_warnings():
                            warnings.simplefilter('error', np.RankWarning)
                            poly = np.polyfit(ys, xs, 2)
                            pred_x = int(np.polyval(poly, win_y_mid))
                            if -margin <= pred_x <= img_w - 1 + margin:
                                rightx_current = max(0, min(img_w - 1, pred_x))
                    except (np.RankWarning, Exception):
                        pass

        if leftx_current >= 0 and rightx_current >= 0 and leftx_current >= rightx_current:
            if len(left_points) < len(right_points):
                left_points = []
            else:
                right_points = []

        left_points.sort(key=lambda p: -p[1])
        right_points.sort(key=lambda p: -p[1])

        vectors = []
        rover_x = img_w / 2.0
        rover_y = float(img_h)
        
        # Dynamic lookahead: use fewer windows if we have fewer valid points
        for side_idx, (points, color) in enumerate([(left_points, (0, 255, 255)), (right_points, (255, 0, 255))]):
            is_left = (side_idx == 0)
            if len(points) >= 2:
                if is_left:
                    self._left_empty_count = 0
                else:
                    self._right_empty_count = 0
                    
                # Use the furthest valid point to capture the full line
                lookahead_idx = len(points) - 1
                bottom_pt = points[0]
                top_pt = points[lookahead_idx]
                
                # --- SLOPE FILTER (Temporal Continuity) ---
                dx = float(top_pt[0] - bottom_pt[0])
                dy = float(top_pt[1] - bottom_pt[1])
                
                if dy == 0:
                    current_slope = 999.0
                else:
                    current_slope = dx / dy
                
                if is_left:
                    if self.last_left_slope is not None:
                        if abs(current_slope - self.last_left_slope) > 3.0:
                            self.left_reject_count += 1
                            if self.left_reject_count < 5:
                                continue  # Reject as temporary noise
                        self.left_reject_count = 0
                    self.last_left_slope = current_slope
                else:
                    if self.last_right_slope is not None:
                        if abs(current_slope - self.last_right_slope) > 3.0:
                            self.right_reject_count += 1
                            if self.right_reject_count < 5:
                                continue
                        self.right_reject_count = 0
                    self.last_right_slope = current_slope
                
                dist = np.linalg.norm(np.array(bottom_pt) - np.array([rover_x, rover_y]))
                vectors.append([top_pt, bottom_pt, dist])
                cv2.line(image, tuple(bottom_pt), tuple(top_pt), color, 3)
            else:
                if is_left:
                    self._left_empty_count += 1
                    if self._left_empty_count >= 5:
                        self.last_left_slope = None
                else:
                    self._right_empty_count += 1
                    if self._right_empty_count >= 5:
                        self.last_right_slope = None

        return vectors, image

    def process_image_for_edge_vectors(self, image):
        """
        Applies Inverse Perspective Mapping (Birds-Eye View) and extracts lane vectors.
        """
        self.image_height, self.image_width, _ = image.shape
        h, w = self.image_height, self.image_width

        # 1. Convert to HSV and apply blur to reduce noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # 2. Binary Thresholding
        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 255, 40])
        thresh = cv2.inRange(hsv, lower_black, upper_black)

        # Morphological cleanup: remove noise and fill small gaps in lane lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)


        # 3. Inverse Perspective Mapping (Birds-Eye View)
        # Define a trapezoid on the camera image pointing down the road
        src_pts = np.float32([
            [w * 0.1, h * 0.55],    # Top-left (horizon)
            [w * 0.9, h * 0.55],    # Top-right
            [w * 1.0, h * 1.0],     # Bottom-right
            [w * 0.0, h * 1.0]      # Bottom-left
        ])
        
        # Define the rectangular map layout
        # We warp it so the track lanes become parallel vertical lines
        dst_pts = np.float32([
            [w * 0.25, 0],          # Top-left
            [w * 0.75, 0],          # Top-right
            [w * 0.75, h],          # Bottom-right
            [w * 0.25, h]           # Bottom-left
        ])
        
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_thresh = cv2.warpPerspective(thresh, M, (w, h), flags=cv2.INTER_NEAREST)
        
        # Create a color debug image for the warped view
        debug_img = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR)

        # 4. Compute vectors from the warped birds-eye view
        vectors, debug_img = self.compute_vectors_from_image(debug_img, warped_thresh)

        # 5. Sort vectors based on distance from buggy (bottom-center of the warped image)
        vectors = sorted(vectors, key=lambda x: x[2])

        # 6. Split vectors based on left/right halves of the warped image
        half_width = self.image_width / 2
        vectors_left = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) < half_width]
        vectors_right = [v for v in vectors if ((v[0][0] + v[1][0]) / 2) >= half_width]

        if vectors_left:
            vectors_left = [vectors_left[0]]
        if vectors_right:
            vectors_right = [vectors_right[0]]

        final_vectors = []
        # Select the closest vector from each side (left/right)
        for side_vectors in [vectors_left, vectors_right]:
            if len(side_vectors) > 0:
                best_vector = side_vectors[0]
                # Draw the selected key lane vector in green on the debug image
                cv2.line(debug_img, tuple(best_vector[0]), tuple(best_vector[1]), GREEN_COLOR, 2)
                final_vectors.append(best_vector[:2])

        # Publish visual debugging images (now in Top-Down view!)
        self.publish_debug_image(self.publisher_thresh_image, warped_thresh)
        self.publish_debug_image(self.publisher_vector_image, debug_img)

        return final_vectors

    def camera_image_callback(self, message):
        """Processes incoming camera frames and publishes detected EdgeVectors."""
        self._frame_count += 1
        if self._frame_count % 2 == 0:
            if self._last_vectors_msg is not None:
                self.publisher_edge_vectors.publish(self._last_vectors_msg)
            return

        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            self.get_logger().warn('Failed to decode camera image')
            return

        vectors = self.process_image_for_edge_vectors(image)

        # Construct and publish the ROS 2 EdgeVectors message
        vectors_message = EdgeVectors()
        vectors_message.image_height = image.shape[0]
        vectors_message.image_width = image.shape[1]
        vectors_message.vector_count = 0

        # Vector 1 (usually representing Left boundary)
        if len(vectors) > 0:
            vectors_message.vector_1[0].x = float(vectors[0][0][0])
            vectors_message.vector_1[0].y = float(vectors[0][0][1])
            vectors_message.vector_1[1].x = float(vectors[0][1][0])
            vectors_message.vector_1[1].y = float(vectors[0][1][1])
            vectors_message.vector_count += 1

        # Vector 2 (usually representing Right boundary)
        if len(vectors) > 1:
            vectors_message.vector_2[0].x = float(vectors[1][0][0])
            vectors_message.vector_2[0].y = float(vectors[1][0][1])
            vectors_message.vector_2[1].x = float(vectors[1][1][0])
            vectors_message.vector_2[1].y = float(vectors[1][1][1])
            vectors_message.vector_count += 1

        self._last_vectors_msg = vectors_message
        self.publisher_edge_vectors.publish(vectors_message)

def main(args=None):
    rclpy.init(args=args)
    node = EdgeVectorsPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

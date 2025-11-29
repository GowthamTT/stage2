#!/usr/bin/env python3
'''
# Team ID:          eYRC#2655
# Theme:            Krishi coBot
# Author List:      <Pragadeshwaran J, Santhosh GS, Sanjeeth G, Gowtham IP>
# Filename:         task1c.py
# Functions:        colorimagecb, depthimagecb, camera_info_cb, process_image, match_existing_fruit, main
# Global variables: SHOW_IMAGE
'''

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge, CvBridgeError
import cv2
import numpy as np
import tf2_ros
from geometry_msgs.msg import TransformStamped
import math
from rclpy.duration import Duration
from rclpy.time import Time

# SHOW_IMAGE: Boolean flag to control OpenCV display (set False to disable visualization)
SHOW_IMAGE = True


class BadFruitDetector(Node):
    '''
    Purpose:
    ---
    This class implements a ROS2 node that detects "bad fruits" from RGB and depth camera data.
    It identifies brownish spots on fruits using HSV thresholding and publishes TF transforms
    for each detected fruit with respect to the robot's base frame.
    '''

    def __init__(self):
        '''
        Purpose:
        ---
        Initializes the ROS2 node, sets up camera topic subscriptions, TF broadcaster,
        and initializes detection parameters and camera calibration values.

        Input Arguments:
        ---
        None

        Returns:
        ---
        None

        Example call:
        ---
        node = BadFruitDetector()
        '''

        super().__init__('bad_fruit_detector')

        # teamid: unique team identifier used in TF naming
        self.teamid = '2655'

        # cv_image: latest RGB image from the camera
        # depth_image: latest depth image from the camera
        self.cv_image = None
        self.depth_image = None

        # Camera intrinsic parameters
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.image_width = None
        self.image_height = None

        # CvBridge instance to convert ROS Image messages to OpenCV images
        self.bridge = CvBridge()

        # Subscriptions for RGB, depth, and camera info
        self.create_subscription(Image, '/camera/image_raw', self.colorimagecb, 10)
        self.create_subscription(Image, '/camera/depth/image_raw', self.depthimagecb, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.camera_info_cb, 10)

        # TF broadcaster and buffer setup
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Timer to process images periodically (5 Hz)
        self.create_timer(0.2, self.process_image)

        # detected_fruits: list to store detected fruits as tuples (id, x, y, z)
        self.detected_fruits = []


    def colorimagecb(self, data):
        '''
        Purpose:
        ---
        Callback function to handle RGB image data.
        Converts incoming ROS image messages to OpenCV BGR images.

        Input Arguments:
        ---
        `data` : [sensor_msgs.msg.Image]
            The raw RGB image from the camera.

        Returns:
        ---
        None

        Example call:
        ---
        Called automatically by ROS when a new RGB image is received.
        '''

        try:
            # Convert RGB -> BGR for OpenCV compatibility
            rgb_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='rgb8')
            self.cv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error in colorimagecb: {e}")


    def depthimagecb(self, data):
        '''
        Purpose:
        ---
        Callback function to handle depth image data.
        Converts ROS depth image messages to OpenCV arrays.

        Input Arguments:
        ---
        `data` : [sensor_msgs.msg.Image]
            The depth image from the camera (in mm or meters).

        Returns:
        ---
        None

        Example call:
        ---
        Called automatically by ROS when a new depth image is received.
        '''

        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error in depthimagecb: {e}")


    def camera_info_cb(self, msg: CameraInfo):
        '''
        Purpose:
        ---
        Callback function that extracts and stores camera intrinsic parameters.

        Input Arguments:
        ---
        `msg` : [sensor_msgs.msg.CameraInfo]
            Contains camera intrinsic matrix and image dimensions.

        Returns:
        ---
        None

        Example call:
        ---
        Called automatically when camera calibration data is received.
        '''

        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.image_width = msg.width
        self.image_height = msg.height


    def process_image(self):
        '''
        Purpose:
        ---
        Processes the latest RGB and depth images to detect bad fruits based on HSV color thresholding.
        Computes 3D positions for detected fruits, assigns unique IDs, and publishes two-step TF transforms
        for visualization in RViz or for robot manipulation.

        Input Arguments:
        ---
        None

        Returns:
        ---
        None

        Example call:
        ---
        Called periodically by a ROS timer at 5 Hz.
        '''

        if self.cv_image is None or self.depth_image is None or self.fx is None:
            return

        # Create a copy to visualize detection results
        display_image = self.cv_image.copy()

        # Convert image to HSV for color segmentation
        img_hsv = cv2.cvtColor(display_image, cv2.COLOR_BGR2HSV)

        # HSV range tuned to detect brownish/rotten areas on fruits
        lower = np.array([12, 20, 102])
        upper = np.array([17, 33, 153])
        mask = cv2.inRange(img_hsv, lower, upper)

        if SHOW_IMAGE:
            cv2.imshow("mask", mask)

        # Find contours of detected regions
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 500:
                continue  # Ignore small noise

            M = cv2.moments(cnt)
            if M['m00'] == 0:
                continue

            cX = int(M['m10'] / M['m00'])
            cY = int(M['m01'] / M['m00'])

            # Safe depth extraction from center pixel
            distance = None
            h, w = self.depth_image.shape[:2]
            if 0 <= cY < h and 0 <= cX < w:
                depth_val = self.depth_image[cY, cX]

                # Handle both 16UC1 (mm) and 32FC1 (m) depth formats
                if self.depth_image.dtype == np.uint16:
                    distance = depth_val / 1000.0 if depth_val > 0 else None
                elif self.depth_image.dtype in [np.float32, np.float64]:
                    distance = float(depth_val) if depth_val > 0 else None

            # Discard invalid or out-of-range distances
            if distance is None or distance > 1.5 or distance < 0.2:
                continue

            # Convert pixel (u,v,depth) to camera frame coordinates (x,y,z)
            y = -(cX - self.cx) * distance / self.fx
            z = -(cY - self.cy) * distance / self.fy
            x = distance

            # Check if fruit is already tracked
            fruit_id = self.match_existing_fruit(x, y, z)

            # --- Two-Step TF Broadcasting ---

            # Step 1: Broadcast transform from camera_link to cam_<id>
            t_cam = TransformStamped()
            t_cam.header.stamp = self.get_clock().now().to_msg()
            t_cam.header.frame_id = 'camera_link'
            t_cam.child_frame_id = f'cam_{fruit_id}'
            t_cam.transform.translation.x = x
            t_cam.transform.translation.y = y
            t_cam.transform.translation.z = z
            t_cam.transform.rotation.x = 0.0
            t_cam.transform.rotation.y = 0.0
            t_cam.transform.rotation.z = 0.0
            t_cam.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(t_cam)

            # Step 2: Lookup base_link transform and broadcast final TF
            TARGET_FRAME = 'base_link'
            SOURCE_FRAME = f'cam_{fruit_id}'
            FINAL_FRAME = f'{self.teamid}_bad_fruit_{fruit_id}'

            try:
                t_base = self.tf_buffer.lookup_transform(
                    TARGET_FRAME,
                    SOURCE_FRAME,
                    Time(),
                    timeout=Duration(seconds=0.1)
                )

                t_final = t_base
                t_final.child_frame_id = FINAL_FRAME
                self.tf_broadcaster.sendTransform(t_final)

            except tf2_ros.LookupException as ex:
                self.get_logger().warn(
                    f'Could not transform {TARGET_FRAME} to {SOURCE_FRAME}: {ex}',
                    throttle_duration_sec=1.0
                )
            except Exception as ex:
                self.get_logger().error(f'Unexpected TF lookup error: {ex}')

            # Optional visualization for debugging
            if SHOW_IMAGE:
                x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(cnt)
                cv2.rectangle(display_image, (x_rect, y_rect),
                              (x_rect + w_rect, y_rect + h_rect), (0, 0, 255), 2)
                cv2.circle(display_image, (cX, cY), 5, (0, 255, 0), -1)
                cv2.putText(display_image, f'bad_fruit', (x_rect, y_rect - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Display detection results
        if SHOW_IMAGE and self.cv_image is not None:
            cv2.imshow("Bad Fruit Detection", display_image)
            cv2.waitKey(1)


    def match_existing_fruit(self, x, y, z, threshold=0.05):
        '''
        Purpose:
        ---
        Matches a newly detected fruit to an existing one based on Euclidean distance
        in 3D space, updating existing entries or assigning a new ID as needed.

        Input Arguments:
        ---
        `x` : [float]
            X-coordinate of fruit in camera frame.

        `y` : [float]
            Y-coordinate of fruit in camera frame.

        `z` : [float]
            Z-coordinate of fruit in camera frame.

        `threshold` : [float]
            Maximum 3D distance (in meters) to consider as the same fruit.

        Returns:
        ---
        `fruit_id` : [int]
            ID of matched or newly created fruit.

        Example call:
        ---
        fruit_id = self.match_existing_fruit(x, y, z)
        '''

        for i, (fid, fx, fy, fz) in enumerate(self.detected_fruits):
            dist = math.sqrt((x - fx)**2 + (y - fy)**2 + (z - fz)**2)
            if dist < threshold:
                # Update existing fruit position
                self.detected_fruits[i] = (fid, x, y, z)
                return fid

        # Create a new fruit ID
        new_id = len(self.detected_fruits) + 1
        self.detected_fruits.append((new_id, x, y, z))
        return new_id


def main(args=None):
    '''
    Purpose:
    ---
    Initializes the ROS2 environment, creates and spins the BadFruitDetector node,
    and ensures proper shutdown handling on exit.

    Input Arguments:
    ---
    None

    Returns:
    ---
    None

    Example call:
    ---
    Called automatically when the script is executed.
    '''

    rclpy.init(args=args)
    node = BadFruitDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("Shutting down BadFruitDetector")
        node.destroy_node()
        rclpy.shutdown()
        if SHOW_IMAGE:
            cv2.destroyAllWindows()


# Function Name:    main (built-in)
# Inputs:           None
# Outputs:          None
# Purpose:          Starts the BadFruitDetector node for fruit detection and TF publishing.
if __name__ == '__main__':
    main()


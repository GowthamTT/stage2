#!/usr/bin/env python3

'''
# Team ID:          < eYRC#2655 >
# Theme:            < Krishi coBot >
# Author List:      < Pragadeshwaran J, Sanjeeth G, Santhosh GS, Gowtham IP >
# Filename:         bad_fruit_detector.py
# Functions:        __init__, colorimagecb, depthimagecb, camera_info_cb, 
#                   process_image, match_existing_fruit, main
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

# Global variable to control CV window visibility
SHOW_IMAGE = True  # set False to disable imshow

class BadFruitDetector(Node):
    '''
    Purpose:
    ---
    This class creates a ROS2 node to detect "bad fruits" (brownish spots)
    using the robot's camera. It subscribes to color images, depth images,
    and camera info. It identifies bad fruit contours using HSV color
    thresholding, calculates their 3D position in the camera's frame,
    and then broadcasts their final pose relative to the robot's 'base_link'
    as a TF transform.
    '''
    def __init__(self):
        '''
        Purpose:
        ---
        Initializes the ROS2 node 'bad_fruit_detector'. It sets up
        subscribers for color/depth images and camera info, initializes
        TF broadcasters/listeners, and creates a timer for the main
        image processing loop.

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

        # Team id
        self.teamid = '2655'

        # CV images
        self.cv_image = None
        self.depth_image = None

        # Camera intrinsics
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.image_width = None
        self.image_height = None

        self.bridge = CvBridge()

        # Subscriptions
        self.create_subscription(Image, '/camera/image_raw', self.colorimagecb, 10)
        self.create_subscription(Image, '/camera/depth/image_raw', self.depthimagecb, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.camera_info_cb, 10)

        # TF broadcaster setup
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Timer to process images periodically
        self.create_timer(0.2, self.process_image)  # 5 Hz

        # List to store (id, x, y, z) of detected fruits
        self.detected_fruits = []  
        


    def colorimagecb(self, data):
        '''
        Purpose:
        ---
        Callback function for the color image subscriber. It converts the
        ROS Image message (RGB8) to an OpenCV image (BGR8) for processing.

        Input Arguments:
        ---
        `data` : [sensor_msgs.msg.Image]
            The incoming color image message from the '/camera/image_raw' topic.

        Returns:
        ---
        None

        Example call:
        ---
        Called automatically by the color image subscriber.
        '''
        try:
            # Convert RGB -> BGR for OpenCV
            rgb_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='rgb8')
            self.cv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error in colorimagecb: {e}")

    def depthimagecb(self, data):
        '''
        Purpose:
        ---
        Callback function for the depth image subscriber. It converts the
        ROS Image message to an OpenCV image.

        Input Arguments:
        ---
        `data` : [sensor_msgs.msg.Image]
            The incoming depth image message from the '/camera/depth/image_raw'
            topic. Encoding is 'passthrough' to handle 16UC1 or 32FC1.

        Returns:
        ---
        None

        Example call:
        ---
        Called automatically by the depth image subscriber.
        '''
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
        except CvBridgeError as e:
            self.get_logger().error(f"CvBridge Error in depthimagecb: {e}")

    def camera_info_cb(self, msg: CameraInfo):
        '''
        Purpose:
        ---
        Callback function for the camera info subscriber. It reads the
        camera's intrinsic parameters (focal lengths, principal point)
        from the K matrix.

        Input Arguments:
        ---
        `msg` : [sensor_msgs.msg.CameraInfo]
            The incoming camera info message from the '/camera/camera_info' topic.

        Returns:
        ---
        None

        Example call:
        ---
        Called automatically by the camera info subscriber.
        '''
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.image_width = msg.width
        self.image_height = msg.height
        # This callback could optionally be destroyed after the first message
        # to save resources, but we'll leave it active for simplicity.
    
    def process_image(self):
        '''
        Purpose:
        ---
        The main processing loop, called by a timer. It performs color-based
        contour detection to find bad fruit spots, extracts their 3D
        position using the depth image and camera intrinsics, assigns an ID,
        and broadcasts the required TF transforms.

        Input Arguments:
        ---
        None

        Returns:
        ---
        None

        Example call:
        ---
        Called automatically by the timer created in `__init__`.
        '''
        if self.cv_image is None or self.depth_image is None or self.fx is None:
            self.get_logger().warn("Waiting for images and camera info...", throttle_duration_sec=2.0)
            return

        display_image = self.cv_image.copy()

        # --- Fruit Detection (HSV Thresholding) ---
        img_hsv = cv2.cvtColor(display_image, cv2.COLOR_BGR2HSV)

        # HSV range for brownish spots
        lower = np.array([12, 20, 102])
        upper = np.array([17, 33, 153])
        mask = cv2.inRange(img_hsv, lower, upper)
        
        if SHOW_IMAGE:
            cv2.imshow("mask", mask)
            
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 500:  # ignore small noise
                continue
            
            M = cv2.moments(cnt)
            if M['m00'] == 0:
                continue
            
            # Get 2D pixel coordinates of the contour's center
            cX = int(M['m10']/M['m00'])
            cY = int(M['m01']/M['m00'])

            # --- 3D Pose Calculation ---
            distance = None
            h, w = self.depth_image.shape[:2]
            if 0 <= cY < h and 0 <= cX < w:
                depth_val = self.depth_image[cY, cX]
                
                if self.depth_image.dtype == np.uint16:
                    distance = depth_val / 1000.0 # Convert mm to meters
                elif self.depth_image.dtype in [np.float32, np.float64]:
                    distance = float(depth_val) # Already in meters
                
                # Ensure valid depth reading
                if distance is not None and (distance <= 0.2 or distance > 1.5):
                    distance = None
            
            if distance is None:
                continue # Skip if depth is invalid

            # Project 2D pixel + depth to 3D camera coordinates (ROS standard)
            # X: forward, Y: left, Z: up
            x_cam = distance # Z (depth) in camera frame maps to X in ROS frame
            y_cam = -(cX - self.cx) * distance / self.fx # X in camera frame maps to -Y in ROS frame
            z_cam = -(cY - self.cy) * distance / self.fy # Y in camera frame maps to -Z in ROS frame

            # Assign an ID to this detected fruit
            fruit_id = self.match_existing_fruit(x_cam, y_cam, z_cam)
            
            # --- Two-Step TF Broadcast ---
            
            # Step 1: Intermediate TF (camera_link -> cam_<fruit_id>)
            t_cam = TransformStamped()
            t_cam.header.stamp = self.get_clock().now().to_msg()
            t_cam.header.frame_id = 'camera_link' # Must match robot URDF
            t_cam.child_frame_id = f'cam_{fruit_id}'
            
            t_cam.transform.translation.x = x_cam
            t_cam.transform.translation.y = y_cam
            t_cam.transform.translation.z = z_cam
            
            t_cam.transform.rotation.w = 1.0 # No rotation

            self.tf_broadcaster.sendTransform(t_cam)

            
            # Step 2: Final TF (base_link -> <team_id>_bad_fruit_<id>)
            TARGET_FRAME = 'base_link'
            SOURCE_FRAME = f'cam_{fruit_id}'
            FINAL_FRAME = f'{self.teamid}_bad_fruit_{fruit_id}'

            try:
                # Lookup transform from base_link to the intermediate frame
                t_base = self.tf_buffer.lookup_transform(
                    TARGET_FRAME,
                    SOURCE_FRAME,
                    Time(),
                    timeout=Duration(seconds=0.1)
                )

                # Re-broadcast this transform with the final child_frame_id
                t_final = t_base
                t_final.child_frame_id = FINAL_FRAME
                self.tf_broadcaster.sendTransform(t_final)
                
            except tf2_ros.LookupException as ex:
                self.get_logger().warn(f'Could not transform {TARGET_FRAME} to {SOURCE_FRAME}: {ex}', throttle_duration_sec=1.0)
            except Exception as ex:
                self.get_logger().error(f'An unexpected error occurred during TF lookup: {ex}')
            
            # --- Visualization (Optional) ---
            if SHOW_IMAGE:
                x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(cnt)
                cv2.rectangle(display_image, (x_rect, y_rect), ( x_rect+w_rect,  y_rect+h_rect), (0, 0, 255), 2)
                cv2.circle(display_image, (cX, cY), 5, (0, 255, 0), -1)
                cv2.putText(display_image, f'bad_fruit_{fruit_id}', (x_rect, y_rect - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)


        if SHOW_IMAGE:
            cv2.imshow("Bad Fruit Detection", display_image)
            cv2.waitKey(1)

    def match_existing_fruit(self, x, y, z, threshold=0.05):
        """
        Purpose:
        ---
        Matches a newly detected fruit (at x, y, z) to a previously
        tracked fruit based on 3D distance. This provides persistence
        to the fruit IDs.

        Input Arguments:
        ---
        `x` : [float]
            The x-coordinate of the detected fruit in the camera frame.
        `y` : [float]
            The y-coordinate of the detected fruit in the camera frame.
        `z` : [float]
            The z-coordinate of the detected fruit in the camera frame.
        `threshold` : [float]
            The maximum 3D distance (in meters) to consider a match.

        Returns:
        ---
        `fid` : [int]
            The persistent ID of the fruit (either a matched existing ID or
            a new ID).

        Example call:
        ---
        id = self.match_existing_fruit(x_pos, y_pos, z_pos)
        """
        for i, (fid, fx, fy, fz) in enumerate(self.detected_fruits):
            # Calculate 3D distance
            dist = math.sqrt((x - fx)**2 + (y - fy)**2 + (z - fz)**2)
            if dist < threshold:
                # Found a match, update its position
                self.detected_fruits[i] = (fid, x, y, z)
                return fid

        # No match found, assign a new ID
        new_id = len(self.detected_fruits) + 1
        self.detected_fruits.append((new_id, x, y, z))
        return new_id

  

def main(args=None):
    '''
    Purpose:
    ---
    Initializes the ROS2 client library, creates the BadFruitDetector node,
    and starts spinning to process callbacks. Handles shutdown gracefully.

    Input Arguments:
    ---
    `args` : [list]
        Command line arguments (passed from sys.argv).

    Returns:
    ---
    None

    Example call:
    ---
    Called automatically when the file is executed.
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
# Purpose:          To execute the bad fruit detector node for Krishi coBot.
if __name__ == '__main__':
    main()

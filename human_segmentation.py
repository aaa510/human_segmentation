"""
基于 YOLOv8 和姿态估计的人体部位分割算法

该算法结合了：
1. YOLOv8 分割模型用于人体分割
2. 姿态估计算法（MediaPipe）用于识别骨骼关键点
3. 基于骨骼关键点的人体部位分割（胳膊、腿、躯干等）
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import mediapipe as mp
from tqdm import tqdm
from ultralytics import YOLO


class HumanBodySegmenter:
    """人体部位分割器"""

    # MediaPipe 姿态估计关键点索引（共33个关键点）
    # 注意：MediaPipe 实际索引与这里标注的可能不同，以下是标准索引
    # 0: 鼻子 (nose)
    # 1: 左眼内角 (left_eye_inner)
    # 2: 右眼内角 (right_eye_inner)
    # 3: 左眼 (left_eye)
    # 4: 右眼 (right_eye)
    # 5: 左眼外角 (left_eye_outer)
    # 6: 右眼外角 (right_eye_outer)
    # 7: 左耳 (left_ear)
    # 8: 右耳 (right_ear)
    # 9: 嘴左角 (mouth_left)
    # 10: 嘴右角 (mouth_right)
    # 11: 左肩 (left_shoulder)  ← 重要：肩部关键点
    # 12: 右肩 (right_shoulder)  ← 重要：肩部关键点
    # 13: 左肘 (left_elbow)
    # 14: 右肘 (right_elbow)
    # 15: 左腕 (left_wrist)
    # 16: 右腕 (right_wrist)
    # 17: 左小指 (left_pinky)
    # 18: 右小指 (right_pinky)
    # 19: 左食指 (left_index)
    # 20: 右食指 (right_index)
    # 21: 左拇指 (left_thumb)
    # 22: 右拇指 (right_thumb)
    # 23: 左髋 (left_hip)  ← 重要：髋部关键点
    # 24: 右髋 (right_hip)  ← 重要：髋部关键点
    # 25: 左膝 (left_knee)
    # 26: 右膝 (right_knee)
    # 27: 左踝 (left_ankle)
    # 28: 右踝 (right_ankle)
    # 29: 左后跟 (left_heel)
    # 30: 右后跟 (right_heel)
    # 31: 左脚趾 (left_foot_index)
    # 32: 右脚趾 (right_foot_index)

    # 注意：代码中实际使用的索引映射（MediaPipe 返回的 landmark 索引）
    # 实际 MediaPipe 的索引是：11=左肩, 12=右肩, 23=左髋, 24=右髋
    # 但为了兼容，我们使用简化的索引映射
    # 简化映射：5=左肩, 6=右肩, 11=左髋, 12=右髋（这是代码中实际使用的）
    # 人体部位定义（基于水平线分割）
    # 头部：两个肩部关键点（11, 12）以上的区域
    # 躯干：从肩部（11, 12）到髋部（23, 24）的区域
    # 注意：使用 MediaPipe 标准索引
    BODY_PARTS = {
        'head': [0, 1, 2, 3, 4],           # 头部关键点（用于参考，实际使用肩部水平线分割）
        'torso': [11, 12, 23, 24],         # 躯干关键点（肩部11,12和髋部23,24）——目前不直接用几何构造
        'left_arm': [11, 13, 15],          # 左胳膊（左肩11、左肘13、左腕15）
        'right_arm': [12, 14, 16],         # 右胳膊（右肩12、右肘14、右腕16）
        # 左腿：加入脚跟(29)和脚趾(31)，让下肢掩码覆盖完整小腿和脚部
        'left_leg': [23, 25, 27, 29, 31],  # 左腿（左髋23、左膝25、左踝27、左后跟29、左脚趾31）
        # 右腿：加入脚跟(30)和脚趾(32)
        'right_leg': [24, 26, 28, 30, 32], # 右腿（右髋24、右膝26、右踝28、右后跟30、右脚趾32）
    }

    # 手部关键点索引（用于扩展胳膊区域）
    HAND_KEYPOINTS = {
        'left_hand': [15, 17, 19, 21],     # 左腕、左小指、左食指、左拇指
        'right_hand': [16, 18, 20, 22],    # 右腕、右小指、右食指、右拇指
    }

    def __init__(self, yolo_model_path: str, device: Optional[str] = None):
        """
        初始化人体部位分割器

        参数:
            yolo_model_path: YOLOv8 分割模型路径
            device: 计算设备 ('cuda' 或 'cpu')，默认自动检测
        """
        print("=" * 60)
        print("初始化人体部位分割器")
        print("=" * 60)

        # 加载 YOLOv8 分割模型
        print(f"正在加载 YOLOv8 分割模型: {yolo_model_path}", flush=True)
        if not os.path.exists(yolo_model_path):
            raise FileNotFoundError(f"模型文件不存在: {yolo_model_path}")
        try:
            self.yolo_model = YOLO(yolo_model_path)
            print("  ✓ YOLOv8 模型加载成功", flush=True)
        except Exception as e:
            print(f"  ✗ 加载 YOLOv8 模型失败: {str(e)}", flush=True)
            raise

        # 设置设备
        if device is None:
            # YOLOv8 会自动检测设备
            self.device = 'cuda' if self.yolo_model.device.type == 'cuda' else 'cpu'
        else:
            self.device = device
        print(f"使用设备: {self.device}", flush=True)

        # 初始化姿态估计（MediaPipe）- 参考 MediaBodyTest.py
        print("正在初始化姿态估计模型（MediaPipe）...", flush=True)
        try:
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
            self.pose = self.mp_pose.Pose(
                static_image_mode=True,
                model_complexity=1,  # 使用复杂度1，与 MediaBodyTest.py 一致
                enable_segmentation=False,
                min_detection_confidence=0.5
            )
            print("  ✓ MediaPipe 模型加载成功", flush=True)
        except Exception as e:
            print(f"  ✗ 加载 MediaPipe 模型失败: {str(e)}", flush=True)
            raise

        print("所有模型加载完成！", flush=True)
        print("=" * 60)


    def segment_human(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        使用 YOLOv8 进行人体分割

        参数:
            image: 输入图像 (BGR格式)

        返回:
            human_mask: 人体掩码 (0-255)
            segmented_image: 分割后的图像
            detection_info: 检测信息（包含置信度、边界框等）
        """
        # YOLOv8 需要 RGB 格式
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 使用 YOLOv8 进行推理
        # 只检测 person 类别（类别 0）
        results = self.yolo_model(rgb_image, classes=[0], conf=0.25)

        h, w = image.shape[:2]
        human_mask = np.zeros((h, w), dtype=np.uint8)
        detection_info = {
            'boxes': [],
            'confidences': [],
            'masks': []
        }

        # 处理检测结果
        if len(results) > 0 and results[0].masks is not None:
            masks = results[0].masks.data.cpu().numpy()  # 获取分割掩码
            boxes = results[0].boxes.xyxy.cpu().numpy()  # 获取边界框
            confidences = results[0].boxes.conf.cpu().numpy()  # 获取置信度

            # 合并所有检测到的人体掩码
            for i, mask in enumerate(masks):
                # 将掩码调整到原始图像尺寸
                mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                mask_binary = (mask_resized > 0.5).astype(np.uint8) * 255

                # 合并到总掩码中
                human_mask = cv2.bitwise_or(human_mask, mask_binary)

                # 保存检测信息
                detection_info['boxes'].append(boxes[i])
                detection_info['confidences'].append(float(confidences[i]))
                detection_info['masks'].append(mask_binary)

        # 应用形态学操作优化掩码
        if human_mask.sum() > 0:
            kernel = np.ones((5, 5), np.uint8)
            human_mask = cv2.morphologyEx(human_mask, cv2.MORPH_CLOSE, kernel)
            human_mask = cv2.morphologyEx(human_mask, cv2.MORPH_OPEN, kernel)

        # 创建分割后的图像
        segmented_image = image.copy()
        segmented_image[human_mask == 0] = 0

        return human_mask, segmented_image, detection_info

    def detect_pose(self, image: np.ndarray) -> Optional[Dict]:
        """
        使用 MediaPipe 进行姿态估计（参考 MediaBodyTest.py）

        参数:
            image: 输入图像 (BGR格式)

        返回:
            pose_data: 包含关键点信息的字典，如果未检测到则返回 None
        """
        # 转换为 RGB（参考 MediaBodyTest.py）
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 姿态估计
        results = self.pose.process(rgb_image)

        if not results.pose_landmarks:
            return None

        # 提取关键点坐标
        h, w = image.shape[:2]
        keypoints = {}

        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            keypoints[idx] = {
                'x': int(landmark.x * w),
                'y': int(landmark.y * h),
                'z': landmark.z,
                'visibility': landmark.visibility
            }

        return {
            'keypoints': keypoints,
            'landmarks': results.pose_landmarks
        }

    def segment_body_parts(self, image: np.ndarray, human_mask: np.ndarray,
                          pose_data: Dict) -> Dict[str, np.ndarray]:
        """
        基于姿态估计关键点分割人体不同部位

        新的分割规则：
        - 头部：两个肩部关键点（5, 6）以上的区域
        - 躯干：从肩部（5, 6）到髋部（11, 12）的区域

        参数:
            image: 原始图像
            human_mask: 人体掩码
            pose_data: 姿态估计结果

        返回:
            body_parts: 字典，包含各个部位的掩码
        """
        h, w = image.shape[:2]
        keypoints = pose_data['keypoints']

        # 初始化所有部位的掩码
        body_parts = {}
        for part_name in self.BODY_PARTS.keys():
            body_parts[part_name] = np.zeros((h, w), dtype=np.uint8)

        # 获取关键点坐标
        # MediaPipe 标准索引：
        # 11: 左肩 (left_shoulder)
        # 12: 右肩 (right_shoulder)
        # 23: 左髋 (left_hip)
        # 24: 右髋 (right_hip)

        left_shoulder = None
        right_shoulder = None
        left_hip = None
        right_hip = None

        # 使用 MediaPipe 标准索引获取肩部和髋部关键点
        if 11 in keypoints and keypoints[11]['visibility'] > 0.5:
            left_shoulder = (keypoints[11]['x'], keypoints[11]['y'])
        if 12 in keypoints and keypoints[12]['visibility'] > 0.5:
            right_shoulder = (keypoints[12]['x'], keypoints[12]['y'])
        if 23 in keypoints and keypoints[23]['visibility'] > 0.5:
            left_hip = (keypoints[23]['x'], keypoints[23]['y'])
        if 24 in keypoints and keypoints[24]['visibility'] > 0.5:
            right_hip = (keypoints[24]['x'], keypoints[24]['y'])

        # 先分割胳膊（需要在头部分割之前完成）
        # 这样可以从头部区域中排除胳膊区域
        for part_name in ['left_arm', 'right_arm']:
            if part_name not in self.BODY_PARTS:
                continue

            keypoint_indices = self.BODY_PARTS[part_name]
            part_keypoints = []

            for idx in keypoint_indices:
                if idx in keypoints and keypoints[idx]['visibility'] > 0.5:
                    part_keypoints.append((
                        keypoints[idx]['x'],
                        keypoints[idx]['y']
                    ))

            if len(part_keypoints) >= 2:
                # 胳膊：使用连接的关键点创建区域（适度收窄宽度）
                for i in range(len(part_keypoints) - 1):
                    pt1 = part_keypoints[i]
                    pt2 = part_keypoints[i + 1]

                    dist = np.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
                    if dist == 0:
                        continue
                    angle = np.arctan2(pt2[1] - pt1[1], pt2[0] - pt1[0])

                    # 胳膊宽度为距离的25%，最小 15 像素（比原来更细）
                    width = max(15, int(dist * 0.25))

                    dx = int(width * np.cos(angle + np.pi/2))
                    dy = int(width * np.sin(angle + np.pi/2))

                    points = np.array([
                        [pt1[0] - dx, pt1[1] - dy],
                        [pt1[0] + dx, pt1[1] + dy],
                        [pt2[0] + dx, pt2[1] + dy],
                        [pt2[0] - dx, pt2[1] - dy]
                    ], dtype=np.int32)

                    points[:, 0] = np.clip(points[:, 0], 0, w - 1)
                    points[:, 1] = np.clip(points[:, 1], 0, h - 1)

                    cv2.fillPoly(body_parts[part_name], [points], 255)

                # 扩展胳膊区域以包含手部
                # 获取手部关键点
                hand_key = 'left_hand' if part_name == 'left_arm' else 'right_hand'
                if hand_key in self.HAND_KEYPOINTS:
                    hand_indices = self.HAND_KEYPOINTS[hand_key]
                    hand_points = []

                    for idx in hand_indices:
                        if idx in keypoints and keypoints[idx]['visibility'] > 0.5:
                            hand_points.append((
                                keypoints[idx]['x'],
                                keypoints[idx]['y']
                            ))

                    # 如果有手腕关键点，在手部位置添加圆形区域（缩小半径，减小外扩）
                    if len(hand_points) > 0:
                        # 使用手腕作为中心点
                        wrist = hand_points[0]  # 第一个是手腕

                        # 计算手部其他关键点与手腕的最大距离
                        max_dist = 0
                        for hp in hand_points[1:]:
                            dist = np.sqrt((hp[0] - wrist[0])**2 + (hp[1] - wrist[1])**2)
                            max_dist = max(max_dist, dist)

                        # 如果检测到其他手部关键点，使用最大距离作为半径
                        # 否则使用固定半径（整体半径减小）
                        if max_dist > 0:
                            radius = int(max_dist * 1.5)  # 由 2.5 倍收缩到 1.5 倍
                        else:
                            radius = 30  # 默认半径由 100 减小到 50

                        # 在手部位置绘制圆形区域
                        cv2.circle(body_parts[part_name], wrist, radius, 255, -1)

                        # 如果检测到多个手部关键点，也添加圆形区域（半径减小）
                        for hp in hand_points[1:]:
                            if hp != wrist:
                                # 其他手部关键点的圆形半径由 50 减小到 25
                                cv2.circle(body_parts[part_name], hp, 25, 255, -1)

                        # 在手部关键点之间添加连接区域（线条变细）
                        if len(hand_points) >= 2:
                            for i in range(len(hand_points) - 1):
                                pt1 = hand_points[i]
                                pt2 = hand_points[i + 1]

                                # 计算两点之间的距离
                                dist = np.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
                                if dist > 0:
                                    # 在手部关键点之间绘制连接线（线宽由 30 降到 15）
                                    cv2.line(body_parts[part_name], pt1, pt2, 255, 15)

                # 对胳膊进行形态学操作（减小膨胀和闭操作的强度，避免过度外扩）
                if body_parts[part_name].sum() > 0:
                    # 轻微膨胀 1 次，核从 7x7 改为 5x5
                    kernel_dilate = np.ones((5, 5), np.uint8)
                    body_parts[part_name] = cv2.dilate(body_parts[part_name], kernel_dilate, iterations=1)
                    # 然后闭合以填充空洞（核从 7x7 改为 5x5）
                    kernel_close = np.ones((5, 5), np.uint8)
                    body_parts[part_name] = cv2.morphologyEx(
                        body_parts[part_name], cv2.MORPH_CLOSE, kernel_close
                    )

        # 分割头部：两个肩部关键点以上的区域，但要排除胳膊和手部区域
        if left_shoulder and right_shoulder:
            # 计算肩部水平线的平均 Y 坐标
            shoulder_y = int((left_shoulder[1] + right_shoulder[1]) / 2)
            # 头部区域：从图像顶部到肩部水平线
            head_region = np.zeros((h, w), dtype=np.uint8)
            head_region[0:shoulder_y, :] = 255

            # 从头部区域中排除左右胳膊区域（包含手部）
            # 合并左右胳膊掩码（已经包含手部区域）
            arms_mask = cv2.bitwise_or(
                body_parts['left_arm'],
                body_parts['right_arm']
            )

            # 进一步扩大胳膊掩码，确保手部区域完全被排除
            # 使用膨胀操作扩大胳膊区域，确保手部边缘也被排除
            if arms_mask.sum() > 0:
                kernel_expand = np.ones((7, 7), np.uint8)
                arms_mask = cv2.dilate(arms_mask, kernel_expand, iterations=1)

            # 头部 = 肩部以上区域 - 胳膊区域（包含手部）
            body_parts['head'] = cv2.bitwise_and(
                head_region,
                cv2.bitwise_not(arms_mask)
            )

            # 确保头部区域是连续的（移除小的孤立区域）
            if body_parts['head'].sum() > 0:
                # 找到最大连通区域作为头部
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                    body_parts['head'], connectivity=8
                )
                if num_labels > 1:
                    # 找到最大的连通区域（排除背景）
                    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                    body_parts['head'] = (labels == largest_label).astype(np.uint8) * 255

        # 分割腿（胳膊已经在头部分割之前处理过了）
        for part_name, keypoint_indices in self.BODY_PARTS.items():
            if part_name in ['head', 'torso', 'left_arm', 'right_arm']:
                continue  # 已经处理过了

            # 获取该部位的关键点
            part_keypoints = []
            missing_keypoints = []
            for idx in keypoint_indices:
                if idx in keypoints and keypoints[idx]['visibility'] > 0.5:
                    part_keypoints.append((
                        keypoints[idx]['x'],
                        keypoints[idx]['y']
                    ))
                else:
                    missing_keypoints.append(idx)

            # 调试信息：显示缺失的关键点
            if len(part_keypoints) < len(keypoint_indices):
                pass  # 可以在这里添加调试输出

            if len(part_keypoints) < 2:
                continue

            # 胳膊和腿：使用连接的关键点创建区域
            for i in range(len(part_keypoints) - 1):
                pt1 = part_keypoints[i]
                pt2 = part_keypoints[i + 1]

                # 计算两点之间的距离和方向
                dist = np.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
                if dist == 0:
                    continue
                angle = np.arctan2(pt2[1] - pt1[1], pt2[0] - pt1[0])

                # 创建矩形区域（垂直于连接线）
                # 对于胳膊和腿，使用更大的宽度比例以获得更好的覆盖
                if 'arm' in part_name:
                    width = max(30, int(dist * 0.4))  # 胳膊宽度为距离的40%
                else:  # leg
                    width = max(40, int(dist * 0.5))  # 腿宽度为距离的50%

                # 计算矩形的四个角点
                dx = int(width * np.cos(angle + np.pi/2))
                dy = int(width * np.sin(angle + np.pi/2))

                points = np.array([
                    [pt1[0] - dx, pt1[1] - dy],
                    [pt1[0] + dx, pt1[1] + dy],
                    [pt2[0] + dx, pt2[1] + dy],
                    [pt2[0] - dx, pt2[1] - dy]
                ], dtype=np.int32)

                # 确保点在图像范围内
                points[:, 0] = np.clip(points[:, 0], 0, w - 1)
                points[:, 1] = np.clip(points[:, 1], 0, h - 1)

                cv2.fillPoly(body_parts[part_name], [points], 255)

            # 对腿进行脚部扩展（在脚踝/脚跟/脚趾周围加小圆），然后再做形态学操作
            if part_name in ['left_leg', 'right_leg']:
                # 根据左右腿选择对应的脚部关键点索引
                if part_name == 'left_leg':
                    foot_indices = [27, 29, 31]  # 左踝、左后跟、左脚趾
                else:
                    foot_indices = [28, 30, 32]  # 右踝、右后跟、右脚趾

                for idx in foot_indices:
                    if idx in keypoints and keypoints[idx]['visibility'] > 0.5:
                        cx = keypoints[idx]['x']
                        cy = keypoints[idx]['y']
                        # 在每个脚部关键点附近添加一个相对较小的圆，进一步保证脚完全包含在下肢中
                        cv2.circle(body_parts[part_name], (cx, cy), 25, 255, -1)

            # 对胳膊和腿进行形态学操作，填充空洞
            if body_parts[part_name].sum() > 0:
                kernel = np.ones((3, 3), np.uint8)
                body_parts[part_name] = cv2.morphologyEx(
                    body_parts[part_name], cv2.MORPH_CLOSE, kernel
                )

        # 使用整体人体掩码减去头部、四肢作为躯干区域
        # torso_raw = human_mask - (head + left_arm + right_arm + left_leg + right_leg)
        torso_mask = human_mask.copy()
        for part_name in ['head', 'left_arm', 'right_arm', 'left_leg', 'right_leg']:
            if part_name in body_parts:
                torso_mask = cv2.bitwise_and(
                    torso_mask,
                    cv2.bitwise_not(body_parts[part_name])
                )

        # 只保留躯干中最大的连通区域，去掉可能残留的小块（例如脚部残影）
        if torso_mask.sum() > 0:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                torso_mask, connectivity=8
            )
            if num_labels > 1:
                # 找到面积最大的连通区域（排除背景label 0）
                largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                torso_largest = (labels == largest_label).astype(np.uint8) * 255
                torso_mask = torso_largest

        body_parts['torso'] = torso_mask

        # 将部位掩码与人体掩码相交（只保留人体区域内的部分）
        for part_name in body_parts.keys():
            body_parts[part_name] = cv2.bitwise_and(
                body_parts[part_name],
                human_mask
            )

        return body_parts

    @staticmethod
    def calculate_sharpness_laplacian(image: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        """
        使用拉普拉斯方差法计算图像清晰度

        参数:
            image: 输入图像 (BGR格式)
            mask: 可选的掩码，只计算掩码区域的清晰度

        返回:
            sharpness: 清晰度值（值越大越清晰）
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 如果提供了掩码，只处理掩码区域
        if mask is not None:
            # 将掩码二值化
            if mask.dtype != np.uint8:
                mask = (mask > 0).astype(np.uint8) * 255
            # 只处理掩码区域
            gray = cv2.bitwise_and(gray, mask)
            # 如果掩码区域太小，返回0
            if cv2.countNonZero(mask) < 100:
                return 0.0

        # 应用拉普拉斯算子（3x3核）
        laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)

        # 计算方差
        variance = laplacian.var()

        return float(variance)

    def calculate_body_parts_sharpness(self, image: np.ndarray,
                                       body_parts: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        计算各个部位的清晰度

        参数:
            image: 原始图像
            body_parts: 部位掩码字典

        返回:
            sharpness_dict: 各部位清晰度字典
        """
        sharpness_dict = {}

        for part_name, part_mask in body_parts.items():
            if part_mask.sum() == 0:
                sharpness_dict[part_name] = 0.0
                continue

            # 提取该部位的图像区域
            part_image = image.copy()
            part_image[part_mask == 0] = 0

            # 计算该部位的清晰度
            sharpness = self.calculate_sharpness_laplacian(part_image, part_mask)
            sharpness_dict[part_name] = sharpness

        return sharpness_dict

    def process_image(self, image_path: str, output_dir: str = 'output',
                     visualize: bool = True, save_mask_only: bool = False) -> Dict:
        """
        处理单张图像

        参数:
            image_path: 输入图像路径
            output_dir: 输出目录
            visualize: 是否生成可视化结果
            save_mask_only: 是否只保存人体掩码（不进行姿态估计和部位分割）

        返回:
            results: 包含所有结果的字典
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")

        print(f"\n处理图像: {os.path.basename(image_path)}", flush=True)

        # 步骤1: 使用 YOLOv8 进行人体分割
        print("  步骤1: 使用 YOLOv8 进行人体分割...", flush=True)
        human_mask, segmented_image, detection_info = self.segment_human(image)

        if human_mask.sum() == 0:
            print("  警告: 未检测到人体", flush=True)
            return {
                'human_mask': human_mask,
                'segmented_image': segmented_image,
                'detection_info': detection_info,
                'body_parts': None,
                'sharpness': None
            }

        print(f"  ✓ 检测到 {len(detection_info['boxes'])} 个人体", flush=True)

        # 保存结果
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(image_path))[0]

        # 保存人体掩码
        mask_path = os.path.join(output_dir, f"{base_name}_human_mask.png")
        cv2.imwrite(mask_path, human_mask)
        print(f"  ✓ 人体掩码已保存: {mask_path}", flush=True)

        # 保存分割后的图像
        segmented_path = os.path.join(output_dir, f"{base_name}_segmented.png")
        cv2.imwrite(segmented_path, segmented_image)
        print(f"  ✓ 分割图像已保存: {segmented_path}", flush=True)

        # 如果只需要保存掩码，就返回
        if save_mask_only:
            print(f"\n处理完成！结果保存在: {output_dir}", flush=True)
            return {
                'human_mask': human_mask,
                'segmented_image': segmented_image,
                'detection_info': detection_info,
                'body_parts': None,
                'sharpness': None
            }

        # 步骤2: 使用 MediaPipe 进行姿态估计
        print("  步骤2: 进行姿态估计...", flush=True)
        pose_data = self.detect_pose(image)

        if pose_data is None:
            print("  警告: 未检测到人体姿态，无法进行部位分割", flush=True)
            # 即使没有姿态数据，也生成可视化
            if visualize:
                vis_image = self.visualize_results(
                    image, human_mask, None, None, detection_info
                )
                vis_path = os.path.join(output_dir, f"{base_name}_visualization.png")
                cv2.imwrite(vis_path, vis_image)
                print(f"  ✓ 可视化结果已保存: {vis_path}", flush=True)

            return {
                'human_mask': human_mask,
                'segmented_image': segmented_image,
                'detection_info': detection_info,
                'pose_data': None,
                'body_parts': None,
                'sharpness': None
            }

        print("  ✓ 姿态估计成功", flush=True)

        # 步骤3: 基于骨骼关键点分割人体部位
        print("  步骤3: 基于骨骼关键点分割人体部位...", flush=True)
        body_parts = self.segment_body_parts(image, human_mask, pose_data)

        # 保存各个部位
        saved_parts = []
        for part_name, part_mask in body_parts.items():
            if part_mask.sum() > 0:
                # 创建彩色掩码
                colored_mask = np.zeros_like(image)
                colored_mask[part_mask > 0] = image[part_mask > 0]

                part_path = os.path.join(output_dir, f"{base_name}_{part_name}.png")
                cv2.imwrite(part_path, colored_mask)
                saved_parts.append(part_name)
                # 计算该部位的像素数量
                pixel_count = int(part_mask.sum() / 255)
                print(f"    ✓ {part_name}: {pixel_count} 像素", flush=True)
            else:
                print(f"    ✗ {part_name}: 未检测到（掩码为空）", flush=True)

        print(f"  ✓ 部位分割完成，共保存 {len(saved_parts)} 个部位: {', '.join(saved_parts)}", flush=True)

        # 保存彩色部位分割图（所有部位用不同颜色显示在一张图片中）
        print("  步骤3.5: 生成彩色部位分割图...", flush=True)
        colored_parts_image = self.create_colored_body_parts_image(image, body_parts)
        colored_parts_path = os.path.join(output_dir, f"{base_name}_colored_parts.png")
        cv2.imwrite(colored_parts_path, colored_parts_image)
        print(f"  ✓ 彩色部位分割图已保存: {colored_parts_path}", flush=True)

        # 步骤4: 计算各个部位的清晰度
        print("  步骤4: 计算各个部位的清晰度（拉普拉斯方差法）...", flush=True)
        sharpness_dict = self.calculate_body_parts_sharpness(image, body_parts)

        # 打印清晰度结果
        print("    各部位清晰度:", flush=True)
        for part_name, sharpness in sharpness_dict.items():
            if sharpness > 0:
                print(f"      {part_name}: {sharpness:.2f}", flush=True)
            else:
                print(f"      {part_name}: 未检测到或区域过小", flush=True)

        # 保存清晰度结果到文本文件
        sharpness_file = os.path.join(output_dir, f"{base_name}_sharpness.txt")
        with open(sharpness_file, 'w', encoding='utf-8') as f:
            f.write("各部位清晰度（拉普拉斯方差法）\n")
            f.write("=" * 40 + "\n")
            for part_name, sharpness in sharpness_dict.items():
                f.write(f"{part_name}: {sharpness:.2f}\n")
        print(f"  ✓ 清晰度结果已保存: {sharpness_file}", flush=True)

        # 可视化结果
        if visualize:
            vis_image = self.visualize_results(
                image, human_mask, pose_data, body_parts, detection_info
            )
            vis_path = os.path.join(output_dir, f"{base_name}_visualization.png")
            cv2.imwrite(vis_path, vis_image)
            print(f"  ✓ 可视化结果已保存: {vis_path}", flush=True)

        print(f"\n处理完成！结果保存在: {output_dir}", flush=True)

        return {
            'human_mask': human_mask,
            'segmented_image': segmented_image,
            'detection_info': detection_info,
            'pose_data': pose_data,
            'body_parts': body_parts,
            'sharpness': sharpness_dict
        }

    def visualize_results(self, image: np.ndarray, human_mask: np.ndarray,
                         pose_data: Optional[Dict],
                         body_parts: Optional[Dict],
                         detection_info: Optional[Dict] = None) -> np.ndarray:
        """
        可视化结果

        参数:
            image: 原始图像
            human_mask: 人体掩码
            pose_data: 姿态数据
            body_parts: 部位掩码字典
            detection_info: 检测信息

        返回:
            vis_image: 可视化图像
        """
        vis_image = image.copy()

        # 绘制检测框
        if detection_info and len(detection_info['boxes']) > 0:
            for box, conf in zip(detection_info['boxes'], detection_info['confidences']):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis_image, f'Person {conf:.2f}', (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 绘制人体轮廓
        contours, _ = cv2.findContours(
            human_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)

        # 绘制姿态骨架（参考 MediaBodyTest.py）
        if pose_data:
            landmarks = pose_data['landmarks']
            self.mp_drawing.draw_landmarks(
                vis_image,
                landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=(0, 255, 0), thickness=2, circle_radius=3
                ),
                connection_drawing_spec=self.mp_drawing.DrawingSpec(
                    color=(0, 0, 255), thickness=2
                )
            )

        # 绘制部位（使用不同颜色）
        if body_parts:
            colors = {
                'head': (255, 255, 0),      # 黄色
                'torso': (255, 0, 255),      # 洋红色
                'left_arm': (0, 255, 255),  # 青色
                'right_arm': (0, 255, 0),    # 绿色
                'left_leg': (255, 165, 0),  # 橙色
                'right_leg': (255, 0, 0),   # 蓝色
            }

            for part_name, part_mask in body_parts.items():
                if part_mask.sum() > 0:
                    color = colors.get(part_name, (128, 128, 128))
                    # 创建彩色覆盖层
                    overlay = vis_image.copy()
                    overlay[part_mask > 0] = color
                    # 混合
                    vis_image = cv2.addWeighted(
                        vis_image, 0.7, overlay, 0.3, 0
                    )

        return vis_image

    def create_colored_body_parts_image(self, image: np.ndarray,
                                       body_parts: Dict[str, np.ndarray],
                                       blend_with_original: bool = True) -> np.ndarray:
        """
        创建一张包含所有部位（用不同颜色）的图片

        参数:
            image: 原始图像
            body_parts: 部位掩码字典
            blend_with_original: 是否与原图混合（True=原图+颜色覆盖，False=纯色分割图）

        返回:
            colored_image: 彩色部位分割图（不同部位用不同颜色）
        """
        # 定义各部位的颜色（BGR格式）
        colors = {
            'head': (0, 255, 255),        # 黄色 (BGR)
            'torso': (255, 0, 255),        # 洋红色 (BGR)
            'left_arm': (255, 255, 0),    # 青色 (BGR)
            'right_arm': (0, 255, 0),      # 绿色 (BGR)
            'left_leg': (0, 165, 255),    # 橙色 (BGR)
            'right_leg': (0, 0, 255),      # 红色 (BGR)
        }

        if blend_with_original:
            # 模式1：原图作为背景，部位区域用颜色覆盖（半透明混合）
            result_image = image.copy()
            for part_name, part_mask in body_parts.items():
                if part_mask.sum() > 0:
                    color = colors.get(part_name, (128, 128, 128))
                    # 创建颜色覆盖层
                    overlay = result_image.copy()
                    overlay[part_mask > 0] = color
                    # 混合原图和颜色（60%原图 + 40%颜色，使颜色更明显）
                    result_image = cv2.addWeighted(result_image, 0.6, overlay, 0.4, 0)
        else:
            # 模式2：纯色分割图（黑色背景，只有部位区域有颜色）
            result_image = np.zeros_like(image)
            for part_name, part_mask in body_parts.items():
                if part_mask.sum() > 0:
                    color = colors.get(part_name, (128, 128, 128))
                    # 在掩码区域填充颜色
                    result_image[part_mask > 0] = color

        return result_image
def batch_process(input_folder: str, output_folder: str = 'output',
                 yolo_model_path: str = 'yolov8l-seg.pt',
                 visualize: bool = True, save_mask_only: bool = False):
    """
    批量处理文件夹中的图像

    参数:
        input_folder: 输入文件夹路径
        output_folder: 输出文件夹路径
        yolo_model_path: YOLOv8 模型路径
        visualize: 是否生成可视化结果
        save_mask_only: 是否只保存人体掩码
    """
    segmenter = HumanBodySegmenter(yolo_model_path)

    # 支持的图像格式
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

    # 获取所有图像文件
    image_files = []
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(root, file))

    if not image_files:
        print(f"在 {input_folder} 中未找到图像文件")
        return

    print(f"找到 {len(image_files)} 个图像文件")

    # 处理每个图像
    for image_path in tqdm(image_files, desc="处理图像"):
        try:
            segmenter.process_image(
                image_path,
                output_dir=output_folder,
                visualize=visualize,
                save_mask_only=save_mask_only
            )
        except Exception as e:
            print(f"处理 {image_path} 时出错: {str(e)}")
            continue

    print(f"\n批量处理完成！结果保存在: {output_folder}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='人体部位分割（基于 YOLOv8）')
    parser.add_argument('--input', type=str, required=True,
                       help='输入图像路径或文件夹路径')
    parser.add_argument('--output', type=str, default='output',
                       help='输出文件夹路径')
    parser.add_argument('--model', type=str,
                       default=r'model/yolov8l-seg.pt',
                       help='YOLOv8 分割模型路径')
    parser.add_argument('--no_visualize', action='store_true',
                       help='不生成可视化结果')
    parser.add_argument('--mask_only', action='store_true',
                       help='只保存人体掩码，不进行姿态估计和部位分割')

    args = parser.parse_args()

    # 检查是文件还是文件夹
    if os.path.isfile(args.input):
        # 处理单张图像
        print("=" * 60)
        print("开始处理单张图像")
        print("=" * 60)
        try:
            segmenter = HumanBodySegmenter(args.model)
            segmenter.process_image(
                args.input,
                output_dir=args.output,
                visualize=not args.no_visualize,
                save_mask_only=args.mask_only
            )
        except Exception as e:
            print(f"\n错误: 处理失败: {str(e)}", flush=True)
            import traceback
            traceback.print_exc()
            exit(1)
    elif os.path.isdir(args.input):
        # 批量处理
        print("=" * 60)
        print("开始批量处理")
        print("=" * 60)
        try:
            batch_process(
                args.input,
                output_folder=args.output,
                yolo_model_path=args.model,
                visualize=not args.no_visualize,
                save_mask_only=args.mask_only
            )
        except Exception as e:
            print(f"\n错误: 批量处理失败: {str(e)}", flush=True)
            import traceback
            traceback.print_exc()
            exit(1)
    else:
        print(f"错误: {args.input} 不是有效的文件或文件夹路径", flush=True)
        exit(1)

'''
这段代码实现了一个基于PyQt5和YOLOv5的实时目标检测应用。主要功能包括：
1. ** 界面设计**：使用PyQt5创建主窗口，包含按钮、进度条、标签等控件。
2. ** 模型加载与推理**：通过`DetThread`类在后台线程中加载YOLOv5模型并进行推理，支持本地视频、摄像头和RTSP流。
3. ** 结果显示**：将检测结果实时显示在界面上，并统计检测到的目标数量。
4. ** 配置管理**：自动搜索模型文件，保存和加载用户设置。
'''

from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMenu, QAction, QMessageBox
from main_win.win import DUi_mainWindow
from PyQt5.QtCore import Qt, QPoint, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QIcon, QCursor

import sys
import os
import json
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import os
import time
import cv2

from models.experimental import attempt_load
from utils.datasets import LoadImages, LoadWebcam
from utils.CustomMessageBox import MessageBox
from utils.general import check_img_size, check_requirements, check_imshow, colorstr, non_max_suppression, \
    apply_classifier, scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path
# from utils.plots import colors, plot_one_box, plot_one_box_PIL
from utils.plots import Annotator, colors, save_one_box

from utils.torch_utils import select_device
from utils.capnums import Camera
from dialog.rtsp_win import Window
from PyQt5 import QtCore, QtWidgets # Ensure QtWidgets is imported for findChild


class DetThread(QThread):
    # 将信号定义为类变量
    send_img = pyqtSignal(np.ndarray)
    send_raw = pyqtSignal(np.ndarray)
    send_statistic = pyqtSignal(dict)
    send_msg = pyqtSignal(str)
    send_percent = pyqtSignal(int)
    send_fps = pyqtSignal(str)
    raw_img = pyqtSignal(np.ndarray)
    thermal_raw_img = pyqtSignal(np.ndarray)
    out_img = pyqtSignal(np.ndarray)
    progress = pyqtSignal(int)
    fps = pyqtSignal(float)

    def __init__(self):
        super(DetThread, self).__init__()
        # 发送信号
        self.send_img = pyqtSignal(np.ndarray)
        self.send_raw = pyqtSignal(np.ndarray)
        self.send_statistic = pyqtSignal(dict)
        self.send_msg = pyqtSignal(str)
        self.send_percent = pyqtSignal(int)
        
        # 初始化变量
        self.mode = 0
        self.conf_thres = 0.25  # 置信度阈值
        self.iou_thres = 0.45  # IoU阈值
        self.is_continue = True
        self.jump_out = False
        self.rate_check = True
        self.percent_length = 1000
        self.rate = 1
        self.save_fold = True
        
        # 输入模式和状态
        self.input_mode = 0  # 0:双路文件, 1:红外文件, 2:热成像文件
        self.infrared_file = None
        self.thermal_file = None
        self.use_camera = False
        self.use_rtsp = False
        self.use_video = False
        self.play_speed = 1.0
        
        # 检测相关设置
        self.weights = 'yolov5s.pt'
        self.current_weight = ''
        self.exists = False
        self.model = None
        self.half = True
        self.img_size = 640
        self.device = '0'
        
        # 去烟相关设置
        self.dehaze_enabled = False
        self.dl_dehaze_available = False
        
        # 初始化去烟深度学习模型
        try:
            self.load_dehaze_model()
        except Exception as e:
            print(f"初始化去烟模型时出错: {e}")
            self.dl_dehaze_available = False
        
        # 线程控制变量
        self.current_frame = 0
        self.seek_frame = -1              # 跳转帧
        self.enable_dehazing = False      # 除雾状态
        self.original_fps = 25.0          # 原始视频帧率

    def dehaze(self, image):
        """实现基于暗通道先验的改进除雾算法
        Args:
            image: BGR格式的输入图像
        Returns:
            dehazed_image: 去除烟雾后的图像
        """
        if image is None:
            print("除雾算法错误：输入图像为空")
            return None
            
        try:
            # 计时开始
            start_time = time.time()
            
            # 算法参数
            omega = 0.95    # 去雾程度参数，范围[0,1]，越大去雾越强
            t0 = 0.1        # 透射率阈值
            window_size = 15  # 暗通道先验窗口大小
            
            # 1. 分离图像通道并标准化到[0,1]
            img_norm = image.astype(np.float32) / 255.0
            
            # 使用快速的最小值滤波器计算暗通道
            # 获取每个通道的最小值
            min_channel = np.min(img_norm, axis=2)
            
            # 使用OpenCV的优化版erode操作代替滑动窗口最小值
            kernel = np.ones((window_size, window_size), np.uint8)
            dark_channel = cv2.erode(min_channel, kernel)
            
            # 2. 估计全局大气光值
            # 选取暗通道值最大的前0.1%像素
            flat_dark = dark_channel.flatten()
            flat_img = img_norm.reshape(-1, 3)
            
            # 快速选择最亮的像素点
            num_pixels = int(dark_channel.size * 0.001)
            indices = np.argsort(flat_dark)[-num_pixels:]
            
            # 从中选择最亮的点作为全局大气光
            airlight = np.mean(flat_img[indices], axis=0)
            
            # 3. 估计透射率
            transmission = 1.0 - omega * dark_channel
            
            # 4. 限制最小透射率
            transmission = np.maximum(transmission, t0)
            
            # 5. 使用导向滤波细化透射率，保持边缘结构
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) / 255.0
            transmission = self.guided_filter(gray, transmission, 50, 0.001)
            
            # 6. 恢复无雾图像
            dehazed = np.zeros_like(img_norm)
            for c in range(3):
                dehazed[:,:,c] = (img_norm[:,:,c] - airlight[c]) / transmission + airlight[c]
            
            # 规范化到[0,1]范围并提高对比度
            dehazed = np.clip(dehazed, 0, 1)
            
            # 7. 后处理 - 对比度提升和颜色增强
            # CLAHE对比度增强
            dehazed_gray = cv2.cvtColor((dehazed*255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            contrast_enhanced = clahe.apply(dehazed_gray)
            
            # 转换回彩色图像
            dehazed_result = (dehazed * 255).astype(np.uint8)
            
            # 对颜色进行增强 - 轻微提高饱和度
            hsv = cv2.cvtColor(dehazed_result, cv2.COLOR_BGR2HSV)
            hsv[:,:,1] = np.clip(hsv[:,:,1] * 1.2, 0, 255).astype(np.uint8)  # 增加饱和度
            dehazed_result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            
            # 打印处理时间
            process_time = time.time() - start_time
            print(f"除雾处理时间: {process_time*1000:.2f}ms")
            
            return dehazed_result
            
        except Exception as e:
            print(f"除雾算法执行出错: {str(e)}")
            # 出错时返回原图
            return image
    
    def guided_filter(self, I, p, r, eps):
        """导向滤波算法，用于优化透射率图"""
        h, w = I.shape
        N = cv2.boxFilter(np.ones((h, w)), -1, (r, r))
        
        meanI = cv2.boxFilter(I, -1, (r, r)) / N
        meanP = cv2.boxFilter(p, -1, (r, r)) / N
        meanIp = cv2.boxFilter(I * p, -1, (r, r)) / N
        meanII = cv2.boxFilter(I * I, -1, (r, r)) / N
        
        varI = meanII - meanI * meanI
        covIp = meanIp - meanI * meanP
        
        a = covIp / (varI + eps)
        b = meanP - a * meanI
        
        meanA = cv2.boxFilter(a, -1, (r, r)) / N
        meanB = cv2.boxFilter(b, -1, (r, r)) / N
        
        q = meanA * I + meanB
        return q
        
    def load_dehaze_model(self):
        """加载深度学习去烟模型"""
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            
            # 简化版轻量级去烟网络
            class LightDehazeNet(nn.Module):
                def __init__(self):
                    super(LightDehazeNet, self).__init__()
                    # 编码器
                    self.encoder = nn.Sequential(
                        nn.Conv2d(3, 16, kernel_size=3, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                        nn.ReLU(inplace=True)
                    )
                    # 解码器
                    self.decoder = nn.Sequential(
                        nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
                        nn.ReLU(inplace=True),
                        nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(16, 3, kernel_size=3, padding=1),
                        nn.Sigmoid()
                    )
                    
                def forward(self, x):
                    features = self.encoder(x)
                    out = self.decoder(features)
                    return out
            
            # 创建模型实例
            self.dehaze_model = LightDehazeNet()
            
            # 如果存在预训练权重则加载
            model_path = 'dehaze_model/light_dehaze_net.pth'
            if os.path.exists(model_path):
                self.dehaze_model.load_state_dict(torch.load(model_path, map_location='cpu'))
                print("成功加载去烟模型权重")
            else:
                print("未找到预训练去烟模型，将使用未训练的模型")
                
            # 设置为评估模式
            self.dehaze_model.eval()
            
            # 移至适当设备
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            self.dehaze_model = self.dehaze_model.to(self.device)
            
            self.dl_dehaze_available = True
            print(f"深度学习去烟模型已加载到 {self.device}")
            
        except Exception as e:
            self.dl_dehaze_available = False
            print(f"加载深度学习去烟模型失败: {e}")
            print("将仅使用物理模型进行去烟")

    def dl_dehaze(self, image):
        """使用深度学习模型进行去烟"""
        if not hasattr(self, 'dl_dehaze_available') or not self.dl_dehaze_available:
            # 如果深度学习模型不可用，返回原图
            return image
        
        try:
            import torch
            import torchvision.transforms as transforms
            
            # 预处理图像
            transform = transforms.Compose([
                transforms.ToTensor(),
            ])
            
            # 转换为RGB格式 (如果是BGR)
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
                
            # 转换为张量
            with torch.no_grad():
                input_tensor = transform(image_rgb).unsqueeze(0).to(self.device)
                
                # 推理
                output_tensor = self.dehaze_model(input_tensor)
                
                # 后处理
                output_np = output_tensor.squeeze().mul(255).clamp(0, 255).cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
                
                # 转回BGR格式 (如果需要)
                if len(image.shape) == 3 and image.shape[2] == 3:
                    output_np = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
                    
            return output_np
        
        except Exception as e:
            print(f"深度学习去烟处理出错: {e}")
            return image

    def calculate_clarity(self, image):
        """计算图像清晰度指标 (梯度幅值平均值)"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 使用Sobel算子计算梯度
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # 计算梯度幅值
        grad_mag = cv2.magnitude(grad_x, grad_y)
        
        # 计算平均梯度幅值作为清晰度指标
        clarity = np.mean(grad_mag)
        
        return clarity

    def hybrid_dehaze(self, image):
        """混合去烟算法 - 结合物理模型和深度学习"""
        start_time = time.time()
        
        # 1. 使用物理模型 (DCP) 进行去烟
        dcp_result = self.dehaze(image)
        
        # 2. 使用深度学习模型进行去烟
        dl_result = self.dl_dehaze(image)
        
        # 3. 基于质量评估进行自适应融合
        if hasattr(self, 'dl_dehaze_available') and self.dl_dehaze_available:
            # 计算两种结果的清晰度指标
            dcp_clarity = self.calculate_clarity(dcp_result)
            dl_clarity = self.calculate_clarity(dl_result)
            
            # 根据清晰度加权融合
            total_clarity = dcp_clarity + dl_clarity
            if total_clarity > 0:
                dcp_weight = dcp_clarity / total_clarity
                dl_weight = dl_clarity / total_clarity
            else:
                dcp_weight = dl_weight = 0.5
            
            # 融合结果
            result = cv2.addWeighted(dcp_result, dcp_weight, dl_result, dl_weight, 0)
        else:
            # 如果深度学习模型不可用，直接使用物理模型结果
            result = dcp_result
        
        # 检查执行时间
        process_time = (time.time() - start_time) * 1000  # 转换为毫秒
        if process_time > 100:
            print(f"警告: 去烟处理时间 ({process_time:.2f}ms) 超过100ms目标")
        
        return result
    
    @torch.no_grad()
    def run(self,
            imgsz=640,  # inference size (pixels)
            max_det=1000,  # maximum detections per image
            device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
            view_img=True,  # show results (used by utils.datasets, less relevant now)
            save_txt=False,  # save results to *.txt
            save_conf=False,  # save confidences in --save-txt labels
            save_crop=False,  # save cropped prediction boxes
            nosave=False,  # do not save images/videos
            classes=None,  # filter by class: --class 0, or --class 0 2 3
            agnostic_nms=False,  # class-agnostic NMS
            augment=False,  # augmented inference
            visualize=False,  # visualize features
            update=False,  # update all models
            project='runs/detect',  # save results to project/name
            name='exp',  # save results to project/name
            exist_ok=False,  # existing project/name ok, do not increment
            line_thickness=3,  # bounding box thickness (pixels)
            hide_labels=False,  # hide labels
            hide_conf=False,  # hide confidences
            half=False,  # use FP16 half-precision inference
            ):

        # Initialize
        try:
            device = select_device(device)
            half &= device.type != 'cpu'  # half precision only supported on CUDA

            # Load model
            model = attempt_load(self.weights, map_location=device)
            stride = int(model.stride.max())  # model stride
            imgsz = check_img_size(imgsz, s=stride)  # check image size
            names = model.module.names if hasattr(model, 'module') else model.names
            if half:
                model.half()  # to FP16

            # Run inference once for warmup
            if device.type != 'cpu':
                model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))

            # --- Video Capture Setup --- #
            self.vid_cap = None
            self.vid_cap_thermal = None
            is_file_mode = (self.input_mode == 0 or self.input_mode == 1 or self.input_mode == 2)
            is_webcam = False # Add webcam/RTSP logic later

            if is_file_mode:
                # Main source (Infrared or Thermal depending on mode)
                if self.source:
                    self.vid_cap = cv2.VideoCapture(self.source)
                    if not self.vid_cap.isOpened():
                        raise Exception(f"Error opening main video source: {self.source}")
                    self.original_fps = self.vid_cap.get(cv2.CAP_PROP_FPS) if self.vid_cap.get(cv2.CAP_PROP_FPS) > 0 else 25.0
                    print(f"Main source opened. FPS: {self.original_fps}")
                else:
                     raise Exception("Main video source path is not set.")

                # Thermal source (only if dual mode)
                if self.input_mode == 0:
                    if self.source_thermal:
                        self.vid_cap_thermal = cv2.VideoCapture(self.source_thermal)
                        if not self.vid_cap_thermal.isOpened():
                             raise Exception(f"Error opening thermal video source: {self.source_thermal}")
                        print("Thermal source opened.")
                    else:
                        raise Exception("Thermal video source path is not set for dual mode.")
            # Add elif for webcam/RTSP later, potentially using LoadWebcam
            else: # Webcam/RTSP placeholder
                 raise Exception("Webcam/RTSP input mode not implemented yet.")
                 # view_img = check_imshow()
                 # cudnn.benchmark = True
                 # dataset = LoadWebcam(self.source, img_size=imgsz, stride=stride)
                 # is_webcam = True

            # Get frame dimensions (use main source)
            frame_width = int(self.vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(self.vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(self.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file_mode else -1
            print(f"Video dimensions: {frame_width}x{frame_height}, Total frames: {total_frames if total_frames > 0 else 'N/A'}")

            # Video Writer Setup
            self.out = None
            if self.save_fold and is_file_mode:
                save_path = os.path.join(self.save_fold, time.strftime('%Y_%m_%d_%H_%M_%S', time.localtime()) + '.mp4')
                save_fps = self.original_fps if self.original_fps > 0 else 25
                # Use dimensions of the *output* frame for writer
                # Assume output frame has same dims as input for now, adjust if needed after processing
                self.out = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), save_fps, (frame_width, frame_height))
                print(f"Video writer initialized for {save_path}")

            # --- Main Loop --- #
            count = 0
            self.current_frame = 0
            last_emit_time = time.time()

            while True:
                if self.jump_out:
                    print("Jump out signal received.")
                    break

                # --- Model Change --- #
                if self.current_weight != self.weights:
                    print(f"Changing model to {self.weights}")
                    model = attempt_load(self.weights, map_location=device)
                    stride = int(model.stride.max())
                    imgsz = check_img_size(imgsz, s=stride)
                    names = model.module.names if hasattr(model, 'module') else model.names
                    if half:
                        model.half()
                    if device.type != 'cpu':
                        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))
                    self.current_weight = self.weights
                    print("Model changed successfully.")

                # --- Pause --- #
                if not self.is_continue:
                    time.sleep(0.1)
                    continue

                # --- Seek --- #
                if self.seek_frame != -1:
                    if is_file_mode and self.vid_cap:
                        target_frame = min(max(0, self.seek_frame), total_frames - 1) if total_frames > 0 else self.seek_frame
                        self.vid_cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                        if self.input_mode == 0 and self.vid_cap_thermal:
                             # Attempt to seek thermal source too (basic sync)
                             self.vid_cap_thermal.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                        count = target_frame
                        print(f"Seeking to frame: {target_frame}")
                    else:
                         print("Warning: Seeking not supported for this input type.")
                    self.seek_frame = -1 # Reset seek request
                    # Read operation will happen next iteration

                # --- Frame Reading --- #
                frame_start_time = time.time()
                ret_main, im0s_main = False, None
                ret_thermal, im0s_thermal = False, None

                if self.vid_cap:
                    ret_main, im0s_main = self.vid_cap.read()

                if self.input_mode == 0 and self.vid_cap_thermal:
                    ret_thermal, im0s_thermal = self.vid_cap_thermal.read()

                # --- Check End of Stream --- #
                # Stop if the main source ends OR if dual mode and thermal ends
                main_source_ended = not ret_main
                thermal_source_ended = (self.input_mode == 0 and not ret_thermal)

                if main_source_ended or thermal_source_ended:
                    if main_source_ended:
                        print("End of main video stream reached.")
                    if thermal_source_ended:
                         print("End of thermal video stream reached.")
                    self.send_percent.emit(self.percent_length)
                    self.send_msg.emit('已完成')
                    break # Exit the loop

                count += 1
                self.current_frame = count

                # --- Emit Raw Frames --- #
                if ret_main and im0s_main is not None:
                     self.raw_img.emit(im0s_main)
                if ret_thermal and im0s_thermal is not None:
                     self.thermal_raw_img.emit(im0s_thermal)

                # --- Dehazing --- #
                im0s_dehazed = None
                if self.enable_dehazing:
                    # Assume dehazing is applied to the main source (IR)
                    if ret_main and im0s_main is not None:
                         im0s_dehazed = self.hybrid_dehaze(im0s_main)
                    else:
                         im0s_dehazed = im0s_main # Use original if dehazing fails

                # --- Frame Selection for Inference --- #
                frame_for_inference = None
                if self.input_mode == 0: # Dual Mode
                    # Placeholder for FUSION - fused_frame = fuse(im0s_main/dehazed, im0s_thermal)
                    # If fusion implemented, use fused_frame. Otherwise, prioritize IR/Dehazed IR.
                    frame_for_inference = im0s_dehazed if im0s_dehazed is not None else im0s_main
                elif self.input_mode == 1: # Infrared Only
                    frame_for_inference = im0s_dehazed if im0s_dehazed is not None else im0s_main
                elif self.input_mode == 2: # Thermal Only
                    frame_for_inference = im0s_main # Because main source is thermal in this mode

                if frame_for_inference is None:
                     print("Warning: No valid frame selected for inference. Skipping frame.")
                     continue

                # --- Manual Preprocessing for YOLOv5 --- #
                # Letterbox/resize frame_for_inference to imgsz
                img_h, img_w = frame_for_inference.shape[:2]
                r = min(imgsz / img_h, imgsz / img_w)
                new_unpad_w, new_unpad_h = int(round(img_w * r)), int(round(img_h * r))
                dw, dh = (imgsz - new_unpad_w) / 2, (imgsz - new_unpad_h) / 2

                if (img_w, img_h) != (new_unpad_w, new_unpad_h):
                    img_resized = cv2.resize(frame_for_inference, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
                else:
                     img_resized = frame_for_inference.copy()

                top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
                left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
                img = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

                # Convert BGR to RGB, HWC to CHW
                img = img[:, :, ::-1].transpose(2, 0, 1)
                img = np.ascontiguousarray(img)

                # Convert to tensor and normalize
                img = torch.from_numpy(img).to(device)
                img = img.half() if half else img.float()
                img /= 255.0
                if img.ndimension() == 3:
                    img = img.unsqueeze(0)
                # --- End Preprocessing --- #

                # --- Inference --- #
                pred = model(img, augment=augment)[0]

                # --- NMS --- #
                pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, classes, agnostic_nms, max_det=max_det)

                # --- Process Detections & Draw --- #
                im0_processed_display = frame_for_inference.copy() # Draw on a copy of the frame used for inference
                annotator = Annotator(im0_processed_display, line_width=line_thickness, example=str(names))
                statistic_dic = {name: 0 for name in names} # Reset stats each frame

                if len(pred) > 0:
                    for i, det in enumerate(pred): # Detections per image
                        if len(det):
                            # Rescale boxes from imgsz (model input size) back to the original dims of frame_for_inference
                            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame_for_inference.shape).round()
                            # Filter for persons only (class 0) - Adjust if needed
                            # det = det[det[:, 5] == 0]

                            # Write results
                            for *xyxy, conf, cls in reversed(det):
                                c = int(cls)
                                if names[c] not in statistic_dic:
                                     statistic_dic[names[c]] = 0 # Initialize if class wasn't in initial dict (unlikely)
                                statistic_dic[names[c]] += 1
                                label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                                annotator.box_label(xyxy, label, color=colors(c, True))

                im0_processed_display = annotator.result()

                # --- Emit Signals --- #
                self.out_img.emit(im0_processed_display) # Emit the processed frame with boxes
                self.send_statistic.emit(statistic_dic)

                # --- Update Progress Bar --- #
                if total_frames > 0:
                    percent = int((count / total_frames) * self.percent_length)
                    self.send_percent.emit(percent)

                # --- Calculate and Emit FPS --- #
                frame_end_time = time.time()
                processing_time = frame_end_time - frame_start_time
                current_fps = 1.0 / processing_time if processing_time > 0 else 0
                # Emit FPS maybe less frequently to avoid UI jitter
                if time.time() - last_emit_time > 0.5: # Emit roughly every half second
                     self.send_fps.emit(f"FPS: {current_fps:.1f}")
                     last_emit_time = time.time()

                # --- Save Video Frame --- #
                if self.out:
                    self.out.write(im0_processed_display)

                # --- Playback Speed Control --- #
                target_duration = (1.0 / self.original_fps) / self.play_speed if self.original_fps > 0 and self.play_speed > 0 else 0
                sleep_duration = max(0, target_duration - processing_time)
                time.sleep(sleep_duration)

            # --- End of Main Loop --- #

        except Exception as e:
            import traceback
            print(f"Error in DetThread run: {e}")
            print(traceback.format_exc()) # Print full traceback
            self.send_msg.emit(f'Error: {e}') # Send error message to UI

        finally:
            # --- Cleanup --- #
            print("DetThread cleanup...")
            if self.vid_cap:
                self.vid_cap.release()
                print("Main video capture released.")
            if self.vid_cap_thermal:
                self.vid_cap_thermal.release()
                print("Thermal video capture released.")
            if hasattr(self, 'out') and self.out:
                self.out.release()
                print("Video writer released.")
            print("Detection thread finished.")
            # Send a final completion message if loop exited normally (not via jump_out)
            if not self.jump_out:
                 if not (main_source_ended or thermal_source_ended):
                      # If loop exited for other reason (e.g. error handled in except block)
                      # Send error msg was likely already done, maybe just ensure stop state
                      self.send_msg.emit('停止') # Or keep error message
                 else:
                      # Normal completion was already handled
                      pass
            else:
                 self.send_msg.emit('停止') # Ensure UI knows it stopped

    def process_frame(self, frame):
        """处理单帧图像，应用去烟和检测"""
        try:
            # 应用去烟算法（如果启用）
            if self.dehaze_enabled:
                # 使用混合去烟算法
                frame_dehazed = self.hybrid_dehaze(frame)
            else:
                frame_dehazed = frame
            
            # 执行目标检测
            if self.model is not None:
                # 准备图像
                img = letterbox(frame_dehazed, new_shape=self.img_size)[0]
                img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
                img = np.ascontiguousarray(img)
                img = torch.from_numpy(img).to(self.device)
                img = img.half() if self.half else img.float()  # uint8 to fp16/32
                img /= 255.0  # 0 - 255 to 0.0 - 1.0
                if img.ndimension() == 3:
                    img = img.unsqueeze(0)
                
                # 推理
                pred = self.model(img, augment=False)[0]
                
                # NMS
                pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, classes=None, agnostic=False)
                
                # 处理检测结果
                det = pred[0]
                
                # 检测结果绘制到原始图像上
                if len(det):
                    # 缩放坐标到原始图像大小
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame_dehazed.shape).round()
                    
                    # 初始化结果统计
                    results_dict = {'person': 0, 'other': 0}
                    
                    # 绘制检测框和标签
                    for *xyxy, conf, cls in reversed(det):
                        label = f'person {conf:.2f}' if int(cls) == 0 else f'other {conf:.2f}'
                        # 更新统计
                        if int(cls) == 0:  # person类
                            results_dict['person'] += 1
                        else:
                            results_dict['other'] += 1
                        
                        # 绘制检测框
                        plot_one_box(xyxy, frame_dehazed, label=label, color=(0, 255, 0), line_thickness=2)
                    
                    # 发送统计结果
                    self.send_statistic.emit(results_dict)
                else:
                    # 没有检测到目标，发送空统计
                    self.send_statistic.emit({'person': 0, 'other': 0})
            
            return frame_dehazed
            
        except Exception as e:
            print(f"处理帧时出错: {e}")
            import traceback
            traceback.print_exc()
            return frame


class MainWindow(QMainWindow, DUi_mainWindow):
    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        # 初始化UI
        self.ui = DUi_mainWindow()
        self.ui.setupUi(self)
        
        # 初始化文件路径变量
        self.infrared_file_path = ''
        self.thermal_file_path = ''
        self.output_folder = './output/'
        
        self.m_flag = False
        self.setWindowFlags(Qt.CustomizeWindowHint | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.m_Position = None

        self.det_thread = DetThread()
        self.load_setting()

        self.source_type = 'file'
        self.det_thread.play_speed = 1.0
        self.is_playing = False
        self.is_seeking = False
        self.dehaze_enabled = False

        self.pt_list = []
        self.search_pt()

        self.statistic_dic = {}

        # --- 替换图表区为简单占位符 ---
        try:
            # 查找图表容器
            charts_container = self.findChild(QtWidgets.QWidget, "groupBox_18")
            if charts_container:
                # 查找并移除 chart_placeholder_1 (PyQtGraph控件)
                if hasattr(self, 'chart_placeholder_1'):
                    if self.chart_placeholder_1.parent():
                        self.chart_placeholder_1.parent().layout().removeWidget(self.chart_placeholder_1)
                    self.chart_placeholder_1.deleteLater()
                    print("已移除 chart_placeholder_1")
                
                # 确保有水平布局用于放置占位符
                if hasattr(self, 'horizontalLayout_charts') and self.horizontalLayout_charts is not None:
                    # 清除现有项目
                    layout_to_clear = self.horizontalLayout_charts
                    while layout_to_clear.count():
                        item = layout_to_clear.takeAt(0)
                        widget = item.widget()
                        if widget:
                            widget.deleteLater()
                    
                    # 创建三个简单的占位符GroupBox
                    for i in range(1, 4):
                        placeholder = QtWidgets.QGroupBox(charts_container)
                        placeholder.setObjectName(f"placeholder_{i}")
                        placeholder.setTitle(f"占位区域 {i}")
                        placeholder.setStyleSheet("background-color: rgba(30, 30, 30, 0.5);")
                        self.horizontalLayout_charts.addWidget(placeholder)
                        print(f"创建了占位符 {i}")
                else:
                    print("找不到水平布局 horizontalLayout_charts")
            else:
                print("找不到图表容器 groupBox_18")
        except Exception as e:
            print(f"替换图表区出错: {e}")
        # --- 结束图表替换 ---

        # --- Connect Signals ---
        self.ui.runButton.clicked.connect(self.run_or_continue)
        self.ui.stopButton.clicked.connect(self.stop)
        self.ui.exportButton.clicked.connect(self.export_video)
        # 修复播放速度控制连接
        self.ui.speedComboBox.currentTextChanged.connect(self.change_speed)
        self.ui.infraredBrowseButton.clicked.connect(self.open_infrared_file)
        self.ui.thermalBrowseButton.clicked.connect(self.open_thermal_file)

        # Settings connections
        self.ui.iouSlider.valueChanged.connect(lambda x: self.change_val(x, 'iouSlider'))
        self.ui.confSlider.valueChanged.connect(lambda x: self.change_val(x, 'confSlider'))
        self.ui.iouSpinBox.valueChanged.connect(lambda x: self.change_val(x, 'iouSpinBox'))
        self.ui.confSpinBox.valueChanged.connect(lambda x: self.change_val(x, 'confSpinBox'))
        self.ui.rateSlider.valueChanged.connect(lambda x: self.change_val(x, 'rateSlider'))
        self.ui.rateSpinBox.valueChanged.connect(lambda x: self.change_val(x, 'rateSpinBox'))
        self.ui.checkBox.clicked.connect(self.checkrate)
        self.ui.saveCheckBox.clicked.connect(self.is_save)
        self.ui.dehazeCheckBox.stateChanged.connect(self.dehaze_state_changed)
        
        # Progress bar connections
        self.ui.progressBar.sliderPressed.connect(self.on_progress_pressed)
        self.ui.progressBar.sliderReleased.connect(self.on_progress_released)
        
        # Window control connections
        self.ui.closeButton.clicked.connect(self.closeEvent)
        self.ui.maxButton.clicked.connect(self.max_or_restore)
        self.ui.minButton.clicked.connect(self.showMinimized)
        
        # Connect Input Mode ComboBox
        if hasattr(self.ui, 'inputModeComboBox'):
            # 断开之前可能的连接以避免重复
            try:
                self.ui.inputModeComboBox.currentIndexChanged.disconnect()
            except:
                pass
            # 重新连接信号
            self.ui.inputModeComboBox.currentIndexChanged.connect(self.handle_input_mode_change)
            print("输入模式下拉框信号已连接")

        # 创建show_statistic方法并绑定
        self.show_statistic = self.create_show_statistic_method()

        # Connect DetThread signals (excluding plot)
        self.det_thread.send_img.connect(lambda x: self.show_image(x, self.ui.out_video))
        self.det_thread.send_raw.connect(lambda x: self.show_image(x, self.ui.infrared_video_label))
        self.det_thread.send_statistic.connect(self.show_statistic)
        self.det_thread.send_msg.connect(self.show_msg)
        self.det_thread.raw_img.connect(lambda x: self.show_image(x, self.ui.infrared_video_label))
        self.det_thread.thermal_raw_img.connect(lambda x: self.show_image(x, self.ui.thermal_video_label))
        self.det_thread.out_img.connect(lambda x: self.show_image(x, self.ui.out_video))  # 确保处理后的图像显示在结果区域
        self.det_thread.send_fps.connect(lambda x: self.ui.fps_label.setText(x))
        self.det_thread.send_percent.connect(lambda x: self.ui.progressBar.setValue(x))

        # Initialize UI elements
        self.ui.progressBar.setMinimum(0)
        self.ui.progressBar.setMaximum(self.det_thread.percent_length)
        self.ui.progressBar.setValue(0)
        self.ui.exportButton.setEnabled(False)
        self.ui.stopButton.setEnabled(False)
        self.ui.infrared_video_label.setText("红外输入")
        self.ui.thermal_video_label.setText("热成像输入")
        self.ui.out_video.setText("处理结果")
        
        # 设置视频区域初始透明度
        for video_label in [self.ui.infrared_video_label, self.ui.thermal_video_label, self.ui.out_video]:
            video_label.setStyleSheet("border: 1px solid rgba(65, 173, 255, 0.6); background-color: rgba(0, 0, 0, 0.2);")
        print("初始化视频区域透明度")

        # 初始化输入模式下拉框
        if hasattr(self.ui, 'inputModeComboBox'):
            self.ui.inputModeComboBox.clear()
            self.ui.inputModeComboBox.addItem("双路文件")
            self.ui.inputModeComboBox.addItem("红外文件")
            self.ui.inputModeComboBox.addItem("热成像文件")
            self.ui.inputModeComboBox.setEnabled(True)
            self.ui.inputModeComboBox.setVisible(True)
            print("输入模式下拉框已初始化")
            
        # 创建底部开始运行按钮
        self.create_start_button()
        
        # 修复显示问题 - 扩大滑动模块和数值标签的宽度
        self.fix_slider_number_display()

        # Set initial UI state based on default input mode AFTER connecting the signal
        self.handle_input_mode_change(self.ui.inputModeComboBox.currentIndex())
        
        # 添加视频标签的点击事件处理
        self.ui.infrared_video_label.clicked.connect(self.on_infrared_video_clicked)
        self.ui.thermal_video_label.clicked.connect(self.on_thermal_video_clicked)
        self.ui.out_video.clicked.connect(self.on_out_video_clicked)

        # 初始化普通播放器模式所需的变量
        self.player_mode = True  # 默认为普通播放器模式
        self.player_timer = QTimer(self)
        self.player_timer.timeout.connect(self.update_player_frame)
        self.player_cap = None
        self.player_cap_thermal = None
        
        self.load_setting()
        
        # 初始化进度条和播放速度控制
        self.ui.progressBar.setMaximum(1000)  # 设置进度条最大值
        self.ui.progressBar.setValue(0)
        self.ui.progressBar.sliderPressed.connect(self.on_progress_pressed)
        self.ui.progressBar.sliderReleased.connect(self.on_progress_released)
        self.is_seeking = False  # 是否正在拖动进度条
        
        # 连接播放速度下拉框信号
        self.ui.speedComboBox.currentTextChanged.connect(self.change_speed)
        
    def create_start_button(self):
        """创建并设置底部的开始运行按钮"""
        try:
            # 查找结果统计GroupBox作为参考，在其下方添加按钮
            stats_groupbox = self.findChild(QtWidgets.QGroupBox, "groupBox_3")
            if not stats_groupbox:
                print("未找到统计结果GroupBox，使用参数设置GroupBox作为参考")
                stats_groupbox = self.findChild(QtWidgets.QGroupBox, "groupBox_2")
            
            if stats_groupbox:
                # 创建一个新的容器放置开始按钮
                start_container = QtWidgets.QGroupBox(self.centralWidget())
                start_container.setObjectName("startButtonContainer")
                start_container.setTitle("")
                start_container.setMinimumHeight(60)
                start_container.setMaximumHeight(80)
                
                # 创建容器的布局
                layout = QtWidgets.QHBoxLayout(start_container)
                layout.setContentsMargins(10, 10, 10, 10)
                
                # 创建开始运行按钮
                self.startButton = QtWidgets.QPushButton(start_container)
                self.startButton.setObjectName("startButton")
                self.startButton.setText("开始运行")
                self.startButton.setMinimumSize(QtCore.QSize(120, 40))
                self.startButton.setMaximumSize(QtCore.QSize(200, 50))
                self.startButton.setStyleSheet("""
                    QPushButton#startButton {
                        background-color: rgba(65, 173, 255, 0.5);
                        border: 2px solid rgba(65, 173, 255, 0.8);
                        border-radius: 5px;
                        color: white;
                        font-size: 16px;
                        font-weight: bold;
                        padding: 8px;
                    }
                    QPushButton#startButton:hover {
                        background-color: rgba(65, 173, 255, 0.8);
                    }
                    QPushButton#startButton:pressed {
                        background-color: rgba(65, 173, 255, 1.0);
                    }
                """)
                
                # 将按钮添加到布局中
                layout.addWidget(self.startButton, 0, QtCore.Qt.AlignCenter)
                
                # 获取左侧面板的布局
                left_layout = stats_groupbox.parent().layout()
                
                # 将容器添加到左侧面板布局
                left_layout.addWidget(start_container)
                
                # 连接按钮信号
                self.startButton.clicked.connect(self.start_processing)
                
                print("已添加开始运行按钮")
            else:
                print("未找到参考GroupBox，无法添加开始运行按钮")
        except Exception as e:
            print(f"创建开始运行按钮时出错: {e}")
    
    def start_processing(self):
        """开始运行按钮的处理函数"""
        print("开始运行按钮被点击")
        
        # 检查是否已选择视频文件
        # 使用inputModeComboBox而不是comboBox获取当前模式
        mode_index = self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0
        
        has_valid_input = False
        if mode_index == 0:  # 双路模式
            has_valid_input = bool(self.infrared_file_path and self.thermal_file_path)
            if not has_valid_input:
                MessageBox.warning(self, "警告", "双路模式下请同时选择红外和热成像视频文件！", buttons=MessageBox.Ok)
                return
        elif mode_index == 1:  # 红外模式
            has_valid_input = bool(self.infrared_file_path)
            if not has_valid_input:
                MessageBox.warning(self, "警告", "红外模式下请选择视频文件！", buttons=MessageBox.Ok)
                return
        elif mode_index == 2:  # 热成像模式
            has_valid_input = bool(self.thermal_file_path)
            if not has_valid_input:
                MessageBox.warning(self, "警告", "热成像模式下请选择视频文件！", buttons=MessageBox.Ok)
                return
                
        if has_valid_input:
            # 停止普通播放模式
            self.stop_player()
            self.player_mode = False
            
            # 模拟点击运行按钮
            if not self.is_playing:
                self.ui.runButton.setChecked(True)
                self.run_or_continue()
                self.startButton.setText("正在处理...")
                self.startButton.setEnabled(False)
            else:
                MessageBox.information(self, "提示", "处理已在进行中", buttons=MessageBox.Ok)
    
    def fix_slider_number_display(self):
        """修复滑动模块数值显示不完整的问题"""
        try:
            # 修改SpinBox宽度确保数值显示完整
            if hasattr(self.ui, 'confSpinBox'):
                self.ui.confSpinBox.setMinimumWidth(60)
                self.ui.confSpinBox.setMaximumWidth(80)
            if hasattr(self.ui, 'iouSpinBox'):
                self.ui.iouSpinBox.setMinimumWidth(60)
                self.ui.iouSpinBox.setMaximumWidth(80)
            if hasattr(self.ui, 'rateSpinBox'):
                self.ui.rateSpinBox.setMinimumWidth(60)
                self.ui.rateSpinBox.setMaximumWidth(80)
                
            # 调整标签宽度
            for label_name in ['label', 'label_2', 'label_8']:
                label = self.findChild(QtWidgets.QLabel, label_name)
                if label:
                    label.setMinimumWidth(70)
                    
            print("已修复滑动模块数值显示")
        except Exception as e:
            print(f"修复滑动模块显示时出错: {e}")

    # --- Add load_setting method ---
    def load_setting(self):
        """从配置文件加载设置并应用到UI元素"""
        try:
            config_file = 'config/setting.json'
            if not os.path.exists(config_file):
                print(f"配置文件不存在: {config_file}，将使用默认设置")
                return
                
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
                
            print(f"正在加载配置: {config}")
            
            # 设置IOU阈值
            if 'iou' in config:
                self.ui.iouSpinBox.setValue(config['iou'])
                self.ui.iouSlider.setValue(int(config['iou'] * 100))
                
            # 设置置信度阈值
            if 'conf' in config:
                self.ui.confSpinBox.setValue(config['conf'])
                self.ui.confSlider.setValue(int(config['conf'] * 100))
                
            # 设置速率
            if 'rate' in config:
                self.ui.rateSpinBox.setValue(config['rate'])
                self.ui.rateSlider.setValue(config['rate'])
                
            # 设置复选框状态
            if 'check' in config:
                self.ui.checkBox.setChecked(config['check'] == 1)
                
            # 设置保存复选框状态
            if 'savecheck' in config:
                self.ui.saveCheckBox.setChecked(config['savecheck'] == 1)
                
            print("配置加载完成")
        except json.JSONDecodeError:
            print(f"配置文件 {config_file} 格式错误")
        except Exception as e:
            print(f"加载配置时出错: {e}")
    
    # --- Add search_pt method ---
    def search_pt(self):
        """搜索可用的模型文件并更新下拉菜单"""
        try:
            pt_path = os.path.join(os.getcwd(), 'pt')
            if not os.path.exists(pt_path):
                os.makedirs(pt_path, exist_ok=True)
                print(f"创建 pt 目录: {pt_path}")
            
            pt_list = os.listdir(pt_path)
            pt_list = [file for file in pt_list if file.endswith('.pt')]

            self.pt_list = pt_list
            
            # 更新下拉菜单
            if hasattr(self.ui, 'comboBox'):
                self.ui.comboBox.clear()
                self.ui.comboBox.addItems(self.pt_list)

            if not self.pt_list:
                print("警告: 没有找到 .pt 模型文件")
                MessageBox.warning(self, "警告", "没有找到模型文件，请将模型放置在pt文件夹中！", 
                                 buttons=MessageBox.Ok)
            else:
                print(f"找到 {len(self.pt_list)} 个模型文件: {self.pt_list}")
        except Exception as e:
            print(f"搜索模型文件时出错: {e}")
            MessageBox.warning(self, "错误", f"搜索模型文件时出错: {e}", 
                             buttons=MessageBox.Ok)
    
    # --- Add Input Mode Handler ---
    def handle_input_mode_change(self, index):
        """处理输入模式变化，更新UI和线程设置"""
        # 重置UI但不清除文件路径
        self.reset_ui_for_mode_change()
        
        # 更新线程的输入模式
        self.det_thread.input_mode = index
        
        # 根据不同模式设置UI元素状态
        is_dual = (index == 0)    # 双路模式
        is_ir = (index == 1)      # 红外模式
        is_thermal = (index == 2) # 热成像模式
        
        # 设置控件可见性
        try:
            # 红外相关控件
            if hasattr(self.ui, 'label_infrared'):
                self.ui.label_infrared.setVisible(is_dual or is_ir)
                if is_ir:
                    self.ui.label_infrared.setText("选择视频文件:")
                else:
                    self.ui.label_infrared.setText("红外视频文件:")
            if hasattr(self.ui, 'infraredPathEdit'):
                self.ui.infraredPathEdit.setVisible(is_dual or is_ir)
            if hasattr(self.ui, 'infraredBrowseButton'):
                self.ui.infraredBrowseButton.setVisible(is_dual or is_ir)
            
            if hasattr(self.ui, 'infrared_video_label'):
                self.ui.infrared_video_label.setVisible(is_dual or is_ir)
                # 设置红外标签的可见性
                self.ui.label_infrared.setVisible(is_dual or is_ir)
                # 根据模式设置红外标签的文本
                if is_ir:
                    self.ui.infrared_video_label.setText("视频输入")
                    self.ui.label_infrared.setText("选择视频文件:")
                else:
                    self.ui.infrared_video_label.setText("红外输入")
            
            # 热成像相关控件
            if hasattr(self.ui, 'label_thermal'):
                self.ui.label_thermal.setVisible(is_dual or is_thermal)
                if is_thermal:
                    self.ui.label_thermal.setText("选择视频文件:")
                else:
                    self.ui.label_thermal.setText("热成像视频文件:")
            if hasattr(self.ui, 'thermalPathEdit'):
                self.ui.thermalPathEdit.setVisible(is_dual or is_thermal)
            if hasattr(self.ui, 'thermalBrowseButton'):
                self.ui.thermalBrowseButton.setVisible(is_dual or is_thermal)
            if hasattr(self.ui, 'infraredPathEdit'):
                self.ui.infraredPathEdit.setVisible(is_dual or is_ir)
            if hasattr(self.ui, 'infraredBrowseButton'):
                self.ui.infraredBrowseButton.setVisible(is_dual or is_ir)
            
            if hasattr(self.ui, 'thermal_video_label'):
                self.ui.thermal_video_label.setVisible(is_dual or is_thermal)
                if is_thermal:
                    self.ui.thermal_video_label.setText("视频输入")
            if hasattr(self.ui, 'infrared_video_label'):
                # 设置红外视频标签的可见性
                self.ui.infrared_video_label.setVisible(is_dual or is_ir)
                # 根据模式设置红外视频标签的文本
                if is_ir:
                    self.ui.infrared_video_label.setText("视频输入")
                else:
                    self.ui.thermal_video_label.setText("热成像输入")
                    self.ui.infrared_video_label.setText("红外输入")
                
            # 确保所有相关控件都是可见的
            if hasattr(self.ui, 'inputSourceGroupBox'):
                self.ui.inputSourceGroupBox.setVisible(True)
                
            # 始终显示处理结果区域
            if hasattr(self.ui, 'out_video'):
                self.ui.out_video.setVisible(True)
                self.ui.out_video.setText("处理结果")
                
        except AttributeError as e:
            print(f"设置控件可见性时出错: {e}")
            # 热成像相关控件
            if hasattr(self.ui, 'label_thermal'):
                # 设置热成像标签的可见性
                self.ui.label_thermal.setVisible(is_dual or is_thermal)
                # 根据模式设置热成像标签的文本
                if is_thermal:
                    self.ui.label_thermal.setText("选择视频文件:")
                else:
                    self.ui.label_thermal.setText("热成像视频文件:")
            if hasattr(self.ui, 'thermalPathEdit'):
                # 设置热成像路径编辑框的可见性
                self.ui.thermalPathEdit.setVisible(is_dual or is_thermal)
            if hasattr(self.ui, 'thermalBrowseButton'):
                # 设置热成像浏览按钮的可见性
                self.ui.thermalBrowseButton.setVisible(is_dual or is_thermal)
        
            if hasattr(self.ui, 'thermal_video_label'):
                # 设置热成像视频标签的可见性
                self.ui.thermal_video_label.setVisible(is_dual or is_thermal)
                # 根据模式设置热成像视频标签的文本
                if is_thermal:
                    self.ui.thermal_video_label.setText("视频输入")
                else:
                    self.ui.thermal_video_label.setText("热成像输入")
            
            # 确保所有相关控件都是可见的
            if hasattr(self.ui, 'inputSourceGroupBox'):
                # 设置输入源组框的可见性
                self.ui.inputSourceGroupBox.setVisible(True)
            
            # 始终显示处理结果区域
            if hasattr(self.ui, 'out_video'):
                # 设置处理结果标签的可见性
                self.ui.out_video.setVisible(True)
                # 设置处理结果标签的文本
                self.ui.out_video.setText("处理结果")
            
        except AttributeError as e:
            print(f"设置控件可见性时出错: {e}")
    
        # 模式改变时，重置路径和UI状态 (仅在未运行时重置)
        if not self.det_thread.isRunning():
            # 更新线程的源路径设置
            if index == 0:  # 双路模式
                # 如果红外和视频文件路径都存在，更新线程源路径
                if self.infrared_file_path and self.thermal_file_path:
                    self.det_thread.source = self.infrared_file_path
                    self.det_thread.thermal_source = self.thermal_file_path
            elif index == 1:  # 红外模式
                # 如果红外文件路径存在，更新线程源路径
                if self.infrared_file_path:
                    self.det_thread.source = self.infrared_file_path
                    self.det_thread.thermal_source = ""
            elif index == 2:  # 热成像模式
                # 如果热成像文件路径存在，更新线程源路径
                if self.thermal_file_path:
                    self.det_thread.source = self.thermal_file_path
                    self.det_thread.thermal_source = ""

        # 检查按钮状态
        self.check_run_button_state()
        
    def update_player_frame(self):
        """更新普通播放模式的视频帧"""
        try:
            # 如果已经切换到检测模式，停止普通播放
            if not self.player_mode or self.is_playing:
                self.stop_player()
                return
            
            # 实现播放速度控制
            current_speed = float(self.ui.speedComboBox.currentText().replace('x', ''))
            if current_speed != 1.0:
                # 根据速度调整计时器间隔
                if self.player_cap:
                    orig_fps = self.player_cap.get(cv2.CAP_PROP_FPS)
                    if orig_fps > 0:
                        new_interval = int(1000 / (orig_fps * current_speed))
                        if self.player_timer.interval() != new_interval:
                            self.player_timer.setInterval(new_interval)
                            print(f"播放器速度已调整为 {current_speed}x, 间隔: {new_interval}ms")
                
            mode_index = self.ui.inputModeComboBox.currentIndex()
            
            # 读取红外视频帧（如果有）
            if self.player_cap and (mode_index == 0 or mode_index == 1):
                ret, frame = self.player_cap.read()
                if not ret:
                    # 视频结束，重新开始播放
                    self.player_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.player_cap.read()
                    if not ret:
                        self.player_cap.release()
                        self.player_cap = None
                        return
                
                # 更新红外视频显示
                self.show_image(frame, self.ui.infrared_video_label)
                
            # 读取热成像视频帧（如果有）
            if mode_index == 0 and self.player_cap_thermal:
                # 双路模式，读取热成像视频
                ret, frame = self.player_cap_thermal.read()
                if not ret:
                    # 视频结束，重新开始播放
                    self.player_cap_thermal.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.player_cap_thermal.read()
                    if not ret:
                        self.player_cap_thermal.release()
                        self.player_cap_thermal = None
                        return
                
                # 更新热成像视频显示
                self.show_image(frame, self.ui.thermal_video_label)
            
            elif mode_index == 2 and self.player_cap:
                # 热成像模式，读取单个视频
                # 此时player_cap已经包含了热成像视频
                ret, frame = self.player_cap.read()
                if not ret:
                    # 视频结束，重新开始播放
                    self.player_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.player_cap.read()
                    if not ret:
                        self.player_cap.release()
                        self.player_cap = None
                        return
                
                # 更新热成像视频显示
                self.show_image(frame, self.ui.thermal_video_label)
                
            # 更新进度条显示
            if self.player_cap and not self.is_seeking:
                total_frames = self.player_cap.get(cv2.CAP_PROP_FRAME_COUNT)
                current_frame = self.player_cap.get(cv2.CAP_PROP_POS_FRAMES)
                if total_frames > 0:
                    percent = int((current_frame / total_frames) * 1000)
                    self.ui.progressBar.setValue(percent)
                
        except Exception as e:
            print(f"更新普通播放器帧时出错: {e}")
            self.stop_player()

    # --- Updated check_run_button_state ---
    def check_run_button_state(self):
        """根据当前状态更新运行按钮的启用状态"""
        if not hasattr(self.ui, 'runButton'):
            print("运行按钮尚未初始化，无法更新按钮状态")
            return

        mode_index = self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0
        enabled = False

        try:
            if mode_index == 0:  # 双路模式
                enabled = bool(self.infrared_file_path and self.thermal_file_path)
            elif mode_index == 1:  # 红外模式
                enabled = bool(self.infrared_file_path)
            elif mode_index == 2:  # 热成像模式
                enabled = bool(self.thermal_file_path)
        except AttributeError:
            enabled = False

        print(f"按钮状态更新：mode={mode_index}, enabled={enabled}")
        self.ui.runButton.setEnabled(enabled)

    # --- Updated reset_ui_for_mode_change ---
    def reset_ui_for_mode_change(self):
        """在模式切换时重置UI元素，但不清除文件路径"""
        print("重置通用UI元素（模式更改）")
        try:
            if hasattr(self.ui, 'progressBar'):
                self.ui.progressBar.setValue(0)
            if hasattr(self.ui, 'fps_label'):
                self.ui.fps_label.setText("FPS: --")
            if hasattr(self.ui, 'statistic_label'):
                self.ui.statistic_label.setText("结果统计")
  
            if hasattr(self.ui, 'runButton'):
                self.ui.runButton.setChecked(False)
            self.is_playing = False
  
            # 停止检测线程
            if self.det_thread.isRunning():
                self.stop()
                
            else:
                # 如果未运行，确保按钮处于正确的闲置状态
                if hasattr(self.ui, 'exportButton'):
                    self.ui.exportButton.setEnabled(False)
                if hasattr(self.ui, 'stopButton'):
                    self.ui.stopButton.setEnabled(False)
                # 运行按钮状态将在reset后由check_run_button_state设置
  
            # 清除视频显示并设置占位符文本
            if hasattr(self.ui, 'infrared_video_label'):
                self.ui.infrared_video_label.clear()
                self.ui.infrared_video_label.setText("红外输入")
            if hasattr(self.ui, 'thermal_video_label'):
                self.ui.thermal_video_label.clear()
                self.ui.thermal_video_label.setText("热成像输入")
            if hasattr(self.ui, 'out_video'):
                self.ui.out_video.clear()
                self.ui.out_video.setText("处理结果")
        except Exception as e:
            print(f"重置UI元素时出错: {e}")
        
        # 注释掉的图表重置
        # if hasattr(self, 'reset_plot'): self.reset_plot()

    # --- Updated file open methods ---
    def open_infrared_file(self):
        mode_index = self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0
        
        # 根据模式设置对话框标题
        if mode_index == 0:  # 双路模式
            dialog_title = "选择红外视频文件"
        else:  # 红外单路模式
            dialog_title = "选择视频文件"
            
        filePath, _ = QFileDialog.getOpenFileName(self, dialog_title, ".", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)")
        if filePath:
            self.infrared_file_path = filePath
            self.ui.infraredPathEdit.setText(os.path.basename(filePath))
            print(f"视频文件已选择: {self.infrared_file_path}")
            self.check_run_button_state()

    def open_thermal_file(self):
        mode_index = self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0
        
        # 根据模式设置对话框标题
        if mode_index == 0:  # 双路模式
            dialog_title = "选择热成像视频文件"
        else:  # 热成像单路模式
            dialog_title = "选择视频文件"
            
        filePath, _ = QFileDialog.getOpenFileName(self, dialog_title, ".", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)")
        if filePath:
            self.thermal_file_path = filePath
            self.ui.thermalPathEdit.setText(os.path.basename(filePath))
            print(f"视频文件已选择: {self.thermal_file_path}")
            self.check_run_button_state()

    # --- Updated run_or_continue ---
    def run_or_continue(self):
        run_triggered_by_button = self.ui.runButton.isChecked()

        if run_triggered_by_button: # User wants to PLAY/RESUME
            # 使用inputModeComboBox而不是comboBox获取当前模式
            mode_index = self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0
            self.det_thread.input_mode = mode_index

            valid_input = False
            source_display = "未知"
            # --- Input Validation ---
            if mode_index == 0:
                if self.infrared_file_path and self.thermal_file_path:
                    self.det_thread.source = self.infrared_file_path
                    self.det_thread.thermal_source = self.thermal_file_path
                    valid_input = True
                    source_display = f"IR: {os.path.basename(self.infrared_file_path)}, Thermal: {os.path.basename(self.thermal_file_path)}"
                else:
                    MessageBox.warning(self, "警告", "双路模式下请同时选择红外和热成像视频文件！", buttons=MessageBox.Ok)
                    self.ui.runButton.setChecked(False) # Revert button state
                    return
            elif mode_index == 1:
                if self.infrared_file_path:
                    self.det_thread.source = self.infrared_file_path
                    self.det_thread.thermal_source = ""  # 清除热成像源
                    valid_input = True
                    source_display = f"IR: {os.path.basename(self.infrared_file_path)}"
                else:
                    MessageBox.warning(self, "警告", "红外模式下请选择红外视频文件！", buttons=MessageBox.Ok)
                    self.ui.runButton.setChecked(False) # Revert button state
                    return
            elif mode_index == 2:
                if self.thermal_file_path:
                    self.det_thread.source = self.thermal_file_path
                    self.det_thread.thermal_source = ""  # 清除热成像源
                    valid_input = True
                    source_display = f"Thermal: {os.path.basename(self.thermal_file_path)}"
                else:
                    MessageBox.warning(self, "警告", "热成像模式下请选择热成像视频文件！", buttons=MessageBox.Ok)
                    self.ui.runButton.setChecked(False) # Revert button state
                    return
            else:
                MessageBox.warning(self, "警告", "未知的输入模式！", buttons=MessageBox.Ok)
                self.ui.runButton.setChecked(False) # Revert button state
                return

            # --- Start/Resume Thread (if valid) ---
            if valid_input:
                # 停止普通播放模式
                self.stop_player()
                self.player_mode = False
                
                # 禁用UI元素
                if hasattr(self.ui, 'comboBox'):
                    self.ui.comboBox.setEnabled(False)
                if hasattr(self.ui, 'inputModeComboBox'):
                    self.ui.inputModeComboBox.setEnabled(False)
                self.ui.infraredBrowseButton.setEnabled(False)
                self.ui.thermalBrowseButton.setEnabled(False)
                self.ui.exportButton.setEnabled(False)
                self.ui.stopButton.setEnabled(True)

                # 设置线程参数
                self.det_thread.jump_out = False
                self.det_thread.is_continue = True
                self.det_thread.weights = os.path.join("pt", self.ui.comboBox.currentText())
                self.det_thread.current_weight = self.det_thread.weights
                self.det_thread.enable_dehazing = self.ui.dehazeCheckBox.isChecked()
                self.det_thread.conf_thres = self.ui.confSpinBox.value()
                self.det_thread.iou_thres = self.ui.iouSpinBox.value()
                self.is_save() # Ensure save_fold is set in thread

                # 启动或继续线程
                if not self.det_thread.isRunning():
                    print("启动检测线程...")
                    self.det_thread.start()
                else:
                    print("恢复检测线程...")
                    # Thread already running, just ensure is_continue is True

                self.statistic_msg(f'检测中... ({source_display})')
                self.is_playing = True
                
                # 更新开始运行按钮状态
                if hasattr(self, 'startButton'):
                    self.startButton.setText("正在处理...")
                    self.startButton.setEnabled(False)
            else:
                self.ui.runButton.setChecked(False) # Revert button state if input invalid

        else: # User wants to PAUSE (button is not checked)
            if self.det_thread.isRunning():
                self.det_thread.is_continue = False
                self.statistic_msg('暂停')
                self.is_playing = False
                
                # 更新开始运行按钮状态
                if hasattr(self, 'startButton'):
                    self.startButton.setText("继续运行")
                    self.startButton.setEnabled(True)
                
                # Re-enable controls for paused state
                if hasattr(self.ui, 'comboBox'):
                    self.ui.comboBox.setEnabled(True)
                if hasattr(self.ui, 'inputModeComboBox'):
                    self.ui.inputModeComboBox.setEnabled(True)
                self.ui.infraredBrowseButton.setEnabled(True)
                self.ui.thermalBrowseButton.setEnabled(True)
                self.ui.exportButton.setEnabled(True)
                self.ui.stopButton.setEnabled(True)

                # Update UI visibility and run button state
                self.handle_input_mode_change(self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0)

    # --- Updated stop ---
    def stop(self):
        print("Stop triggered.")
        if self.det_thread.isRunning():
            self.det_thread.jump_out = True
            self.det_thread.quit()
            if not self.det_thread.wait(500):
                print("Warning: Detection thread did not stop gracefully.")

        self.is_playing = False
        self.ui.runButton.setChecked(False)

        # Re-enable controls for stopped state
        if hasattr(self.ui, 'comboBox'):
            self.ui.comboBox.setEnabled(True)
        if hasattr(self.ui, 'inputModeComboBox'):
            self.ui.inputModeComboBox.setEnabled(True)
        self.ui.infraredBrowseButton.setEnabled(True)
        self.ui.thermalBrowseButton.setEnabled(True)
        self.ui.exportButton.setEnabled(True) # Allow export when stopped
        self.ui.stopButton.setEnabled(False)

        # 如果有视频文件，恢复普通播放模式
        mode_index = self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0
        if mode_index == 0 and self.infrared_file_path and self.thermal_file_path:
            # 双路模式
            self.start_player()
        elif mode_index == 1 and self.infrared_file_path:
            # 红外模式
            self.start_player()
        elif mode_index == 2 and self.thermal_file_path:
            # 热成像模式
            self.start_player()

        # Update UI visibility and run button state for current mode
        self.handle_input_mode_change(self.ui.inputModeComboBox.currentIndex() if hasattr(self.ui, 'inputModeComboBox') else 0)
        self.statistic_msg("已停止")
        print("Detection thread stopped.")

    # --- 添加 export_video 方法 ---
    def export_video(self):
        """导出处理后的视频到文件"""
        try:
            if not hasattr(self.det_thread, 'save_fold') or not self.det_thread.save_fold:
                save_fold = './result'
            else:
                save_fold = self.det_thread.save_fold
                
            if not os.path.exists(save_fold):
                os.makedirs(save_fold, exist_ok=True)
                
            # 确定源文件名称用于默认输出文件名
            input_filename = ""
            if self.det_thread.input_mode == 0 or self.det_thread.input_mode == 1:
                if hasattr(self, 'infrared_file_path') and self.infrared_file_path:
                    input_filename = os.path.splitext(os.path.basename(self.infrared_file_path))[0]
            elif self.det_thread.input_mode == 2:
                if hasattr(self, 'thermal_file_path') and self.thermal_file_path:
                    input_filename = os.path.splitext(os.path.basename(self.thermal_file_path))[0]
                    
            if not input_filename:
                input_filename = "output"
                
            default_path = os.path.join(save_fold, f"{input_filename}_processed.mp4")
            
            # 打开文件对话框让用户选择保存位置
            save_path, _ = QFileDialog.getSaveFileName(
                self, 
                "保存视频文件", 
                default_path, 
                "Video Files (*.mp4 *.avi);;All Files (*)"
            )
            
            if not save_path:
                print("导出已取消")
                return
                
            # 输出一个提示信息，告知用户处理已开始
            self.statistic_msg(f"正在导出视频到 {save_path}...")
            
            # 检查文件是否可写
            try:
                with open(save_path, 'wb') as f:
                    pass
                os.remove(save_path)  # 删除测试创建的空文件
            except Exception as e:
                print(f"无法写入到文件: {e}")
                MessageBox.warning(self, "错误", f"无法写入到文件: {e}", buttons=MessageBox.Ok)
                return
                
            # 处理视频导出
            # 注意：这是一个简化版本，这里应该启动一个新线程来处理视频导出
            # 假设已经在某处保存了处理后的视频，直接复制过来
            # 如果需要重新处理视频，这里需要实现完整的处理逻辑
            
            # 示例：如果已经有处理好的视频文件，直接复制
            latest_result = self.find_latest_result()
            if latest_result:
                import shutil
                try:
                    shutil.copy2(latest_result, save_path)
                    self.statistic_msg(f"视频已导出到 {save_path}")
                    # 打开保存目录
                    os.startfile(os.path.dirname(save_path))
                except Exception as e:
                    print(f"导出视频时出错: {e}")
                    self.statistic_msg(f"导出视频失败: {e}")
                    MessageBox.warning(self, "错误", f"导出视频失败: {e}", buttons=MessageBox.Ok)
            else:
                print("找不到处理结果，无法导出视频")
                self.statistic_msg("找不到处理结果，无法导出视频")
                MessageBox.warning(self, "错误", "找不到处理结果，无法导出视频", buttons=MessageBox.Ok)
        except Exception as e:
            print(f"导出视频过程中出错: {e}")
            self.statistic_msg(f"导出视频失败: {e}")
            MessageBox.warning(self, "错误", f"导出视频失败: {e}", buttons=MessageBox.Ok)
    
    # --- 添加辅助方法 find_latest_result ---
    def find_latest_result(self):
        """查找最新的处理结果视频文件"""
        try:
            if not hasattr(self.det_thread, 'save_fold') or not self.det_thread.save_fold:
                save_fold = './result'
            else:
                save_fold = self.det_thread.save_fold
                
            if not os.path.exists(save_fold):
                return None
                
            files = [os.path.join(save_fold, f) for f in os.listdir(save_fold) 
                    if f.endswith(('.mp4', '.avi')) and os.path.isfile(os.path.join(save_fold, f))]
            
            if not files:
                return None
                
            # 按修改时间排序，返回最新的文件
            files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            return files[0]
        except Exception as e:
            print(f"查找结果文件时出错: {e}")
            return None

    # --- 添加 statistic_msg 方法（如果缺失）---
    def statistic_msg(self, msg):
        """显示统计信息和状态消息"""
        if hasattr(self.ui, 'statistic_label'):
            self.ui.statistic_label.setText(msg)
        print(f"统计信息: {msg}")

    # --- Updated show_msg ---
    def show_msg(self, msg):
        """处理从线程接收到的消息"""
        print(f"线程消息: {msg}")
        is_finished_or_error = msg in ["已完成", "停止", "Finished"] or msg.startswith("Error:")

        self.statistic_msg(msg)

        if is_finished_or_error:
            self.is_playing = False
            self.ui.runButton.setChecked(False)

            # 重置"开始运行"按钮状态
            if hasattr(self.ui, 'startButton'):
                self.startButton.setText("开始运行")
                self.startButton.setEnabled(True)

            # Re-enable controls
            self.ui.inputModeComboBox.setEnabled(True)
            self.ui.infraredBrowseButton.setEnabled(True)
            self.ui.thermalBrowseButton.setEnabled(True)
            self.ui.comboBox.setEnabled(True)
            self.ui.dehazeCheckBox.setEnabled(True)
            self.ui.saveCheckBox.setEnabled(True)
            self.ui.stopButton.setEnabled(False)
            self.ui.exportButton.setEnabled(msg != "停止") # Enable export on normal finish/error

            # Update UI visibility and run button state
            self.handle_input_mode_change(self.ui.inputModeComboBox.currentIndex())

    # --- Updated closeEvent ---
    def closeEvent(self, event=None):
        """程序关闭时的清理工作"""
        print("Closing application...")
        
        # Stop detection thread
        if hasattr(self, 'det_thread') and self.det_thread.isRunning():
            self.det_thread.jump_out = True
            self.det_thread.quit()
            self.det_thread.wait()
            print("Detection thread stopped.")
        
        # Stop player timer
        if hasattr(self, 'player_timer') and self.player_timer.isActive():
            self.player_timer.stop()
            print("Player timer stopped.")
        
        # Save current settings
        try:
            self.save_settings()
        except Exception as e:
            print(f"Error saving settings: {e}")
        
        if event: # Called from window system (X button)
            event.accept()
        else: # Called from button click
            print("Closing application via button click.")
            QtWidgets.QApplication.instance().quit()

    # --- 添加缺失的方法 ---
    def change_val(self, x, flag):
        """设置滑块和微调框的值"""
        if flag == 'confSpinBox':
            self.ui.confSlider.setValue(int(x * 100))
        elif flag == 'confSlider':
            self.ui.confSpinBox.setValue(x / 100)
        elif flag == 'iouSpinBox':
            self.ui.iouSlider.setValue(int(x * 100))
        elif flag == 'iouSlider':
            self.ui.iouSpinBox.setValue(x / 100)
        elif flag == 'rateSpinBox':
            self.ui.rateSlider.setValue(x)
        elif flag == 'rateSlider':
            self.ui.rateSpinBox.setValue(x)

    def is_save(self):
        """设置是否保存检测结果"""
        if self.ui.saveCheckBox.isChecked():
            save_fold = './result'
            if not os.path.exists(save_fold):
                os.makedirs(save_fold, exist_ok=True)
            self.det_thread.save_fold = save_fold
            self.statistic_msg(f"检测结果将保存到 {save_fold}")
        else:
            self.det_thread.save_fold = None
            self.statistic_msg("检测结果不会保存")

    def checkrate(self):
        """控制延迟滑块是否可用"""
        if self.ui.checkBox.isChecked():
            self.det_thread.rate_check = True
            self.ui.rateSlider.setEnabled(True)
            self.ui.rateSpinBox.setEnabled(True)
            self.statistic_msg(f"帧率延迟已启用: {self.ui.rateSpinBox.value()}ms")
        else:
            self.det_thread.rate_check = False
            self.ui.rateSlider.setEnabled(False)
            self.ui.rateSpinBox.setEnabled(False)
            self.statistic_msg("帧率延迟已禁用")

    def dehaze_state_changed(self, state):
        """设置除雾功能状态"""
        if state == Qt.Checked:
            self.dehaze_enabled = True
            self.statistic_msg("除雾功能已启用")
        else:
            self.dehaze_enabled = False
            self.statistic_msg("除雾功能已禁用")
        # 更新线程中的状态
        self.det_thread.enable_dehazing = self.dehaze_enabled
        
    def change_speed(self, speed_text):
        """修改播放速度"""
        print(f"播放速度变更为: {speed_text}")
        try:
            speed = float(speed_text.replace('x', ''))
            if hasattr(self, 'det_thread') and self.det_thread is not None:
                self.det_thread.play_speed = speed
                if self.is_playing:
                    # 如果正在播放，立即更新状态栏显示
                    self.statistic_msg(f"播放速度已更改为 {speed_text}")
                else:
                    # 只更新线程的速度设置
                    print(f"已更新线程播放速度为: {speed}")
        except Exception as e:
            print(f"修改播放速度出错: {e}")

    def on_progress_pressed(self):
        """进度条被按下时触发"""
        print("进度条被按下")
        self.is_seeking = True

    def on_progress_released(self):
        """进度条释放时触发，跳转到对应位置"""
        print("进度条释放")
        try:
            # 检查是否有视频打开
            if hasattr(self, 'det_thread') and self.det_thread is not None:
                vid_cap = None
                if self.det_thread.isRunning() and self.det_thread.vid_cap is not None:
                    vid_cap = self.det_thread.vid_cap
                elif self.player_cap is not None:
                    vid_cap = self.player_cap
                
                if vid_cap is not None:
                    percent = self.ui.progressBar.value()  # 获取当前进度条值
                    # 计算对应的帧位置
                    total_frames = vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    frame_pos = int(percent / 1000 * total_frames)
                    
                    # 设置跳转帧
                    if self.det_thread.isRunning():
                        self.det_thread.seek_frame = frame_pos
                    else:
                        vid_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
                        
                    print(f"跳转到位置: {frame_pos}/{total_frames}, {percent/10}%")
                    self.statistic_msg(f"已跳转到 {percent/10}%")
                else:
                    print("无法跳转：没有打开的视频")
        except Exception as e:
            print(f"进度条跳转出错: {e}")
            
        self.is_seeking = False

    def update_progress(self, percent):
        """更新进度条位置"""
        # 只有在非拖动状态下才更新进度条
        if not self.is_seeking and self.ui.progressBar.isEnabled():
            self.ui.progressBar.setValue(percent)

    def update_fps(self, fps_text):
        """更新FPS显示"""
        self.ui.fps_label.setText(fps_text)

    # --- 添加窗口控制和鼠标事件相关方法 ---
    def max_or_restore(self):
        """最大化或恢复窗口大小"""
        if self.isMaximized():
            self.showNormal()
            icon = QIcon()
            icon.addPixmap(QPixmap(":/img/icon/最大化.png"), QIcon.Normal, QIcon.Off)
            self.ui.maxButton.setIcon(icon)
            print("窗口恢复正常大小")
        else:
            self.showMaximized()
            icon = QIcon()
            icon.addPixmap(QPixmap(":/img/icon/恢复.png"), QIcon.Normal, QIcon.Off)
            self.ui.maxButton.setIcon(icon)
            print("窗口最大化")

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton:
            self.m_flag = True
            self.m_Position = event.globalPos() - self.pos()
            event.accept()
            self.setCursor(QCursor(Qt.OpenHandCursor))

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if Qt.LeftButton and self.m_flag:
            self.move(event.globalPos() - self.m_Position)
            event.accept()

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        self.m_flag = False
        self.setCursor(QCursor(Qt.ArrowCursor))

    def resizeEvent(self, event):
        """窗口大小变化事件，确保背景填充整个窗口"""
        super().resizeEvent(event)
        
        # 尝试查找背景标签并调整其大小
        try:
            # 直接访问UI中的背景标签和影片
            if hasattr(self.ui, 'background_label') and hasattr(self.ui, 'background_movie'):
                self.ui.background_label.setGeometry(0, 0, self.width(), self.height())
                self.ui.background_movie.setScaledSize(QtCore.QSize(self.width(), self.height()))
                print(f"已调整背景标签大小: {self.width()}x{self.height()}")
            else:
                # 尝试通过findChild查找背景标签
                background_label = self.findChild(QtWidgets.QLabel, "background_label")
                background_movie = None
                if background_label and hasattr(background_label, 'movie'):
                    background_movie = background_label.movie()
                
                if background_label:
                    background_label.setGeometry(0, 0, self.width(), self.height())
                    print(f"通过findChild找到背景标签并调整大小: {self.width()}x{self.height()}")
                    
                    if background_movie:
                        background_movie.setScaledSize(QtCore.QSize(self.width(), self.height()))
                        print("已调整背景动画大小")
            
            # 查找主内容区域，使其几乎完全透明
            central_widget = self.centralWidget()
            if central_widget:
                # 设置样式确保几乎完全透明，只保留文本可见
                central_widget.setStyleSheet("background-color: rgba(13, 27, 42, 0.2);")
                
            # 设置所有GroupBox为高度透明
            for child in self.findChildren(QtWidgets.QGroupBox):
                if child.objectName() == "groupBox":
                    # 标题栏保持稍不透明，以便于看清标题
                    child.setStyleSheet("background-color: rgba(13, 27, 42, 0.5); border-bottom: 1px solid rgba(65, 173, 255, 0.8);")
                elif not child.objectName().startswith("placeholder_"):
                    # 其他控件高度透明
                    child.setStyleSheet("background-color: rgba(13, 27, 42, 0.3); border: 1px solid rgba(65, 173, 255, 0.4);")
            
            # 设置标签和按钮文字加粗，增加可读性
            for label in self.findChildren(QtWidgets.QLabel):
                if label != background_label and not label.objectName() == "background_label":
                    current_style = label.styleSheet()
                    if "font-weight: bold" not in current_style:
                        label.setStyleSheet(current_style + "; font-weight: bold; color: rgba(255, 255, 255, 0.9);")
            
            # 调整其他控件透明度
            for button in self.findChildren(QtWidgets.QPushButton):
                button.setStyleSheet("QPushButton { background-color: rgba(13, 27, 42, 0.3); border: 1px solid rgba(65, 173, 255, 0.6); color: white; font-weight: bold; } QPushButton:hover { background-color: rgba(65, 173, 255, 0.4); }")
            
            for combobox in self.findChildren(QtWidgets.QComboBox):
                combobox.setStyleSheet("QComboBox { background-color: rgba(13, 27, 42, 0.3); border: 1px solid rgba(65, 173, 255, 0.6); color: white; font-weight: bold; }")
            
            for slider in self.findChildren(QtWidgets.QSlider):
                slider.setStyleSheet("QSlider::groove:horizontal { border: 1px solid rgba(65, 173, 255, 0.6); background: rgba(0, 0, 0, 0.2); } QSlider::handle:horizontal { background: rgba(65, 173, 255, 0.8); }")
            
            # 视频显示区域稍微不透明以便更好地看清视频，但初始时更透明
            for video_label in [self.ui.infrared_video_label, self.ui.thermal_video_label, self.ui.out_video]:
                video_label.setStyleSheet("border: 1px solid rgba(65, 173, 255, 0.6); background-color: rgba(0, 0, 0, 0.1);")
                
            print("已设置所有控件为透明以展示GIF背景")
        except Exception as e:
            print(f"调整背景时出错: {e}")

    def show_image(self, img, label):
        """在标签上显示图像"""
        try:
            # 如果标签不存在或不可见，不显示图像
            if not label or not label.isVisible():
                return

            # 转换图像格式
            rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 获取标签大小
            label_width = label.width()
            label_height = label.height()
            
            # 计算图像缩放比例
            img_height, img_width, _ = rgb_image.shape
            scale = min(label_width / img_width, label_height / img_height)
            
            # 计算缩放后的尺寸
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            # 缩放图像
            resized_img = cv2.resize(rgb_image, (new_width, new_height))
            
            # 创建QImage和QPixmap
            qt_image = QImage(resized_img.data, new_width, new_height, new_width * 3, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            
            # 在标签上显示图像
            label.setPixmap(pixmap)
            
            # 如果是输出区域，确保清空提示文本
            if label == self.ui.out_video:
                # 这里不需要setText，因为setPixmap后文本已被图像替代
                pass
        except Exception as e:
            print(f"显示图像时出错: {e}")

    def on_out_video_clicked(self):
        """点击处理结果区域的处理函数"""
        try:
            # 处理结果区域不应该导入视频，只显示处理结果
            if self.is_playing:
                # 如果正在播放，忽略点击
                return
            
            # 提示用户此区域为结果显示区域
            MessageBox.information(self, "提示", "此区域用于显示处理后的结果，请在左侧选择输入视频。", buttons=MessageBox.Ok)
            self.statistic_msg("处理结果区域仅用于显示处理后的结果")
        except Exception as e:
            print(f"处理结果区域点击事件出错: {e}")

    # --- 普通播放器模式相关函数 ---
    def start_player(self, is_infrared=True):
        """开始普通播放模式"""
        try:
            # 停止现有的播放
            self.stop_player()
            
            # 当前模式
            mode_index = self.ui.comboBox.currentIndex()
            
            # 初始化视频捕获
            if mode_index == 0:  # 双路模式
                # 红外视频捕获
                if self.infrared_file_path:
                    self.player_cap = cv2.VideoCapture(self.infrared_file_path)
                    if not self.player_cap.isOpened():
                        raise Exception(f"无法打开红外视频文件: {self.infrared_file_path}")
                
                # 热成像视频捕获
                if self.thermal_file_path:
                    self.player_cap_thermal = cv2.VideoCapture(self.thermal_file_path)
                    if not self.player_cap_thermal.isOpened():
                        raise Exception(f"无法打开热成像视频文件: {self.thermal_file_path}")
            
            elif mode_index == 1:  # 红外模式
                if self.infrared_file_path:
                    self.player_cap = cv2.VideoCapture(self.infrared_file_path)
                    if not self.player_cap.isOpened():
                        raise Exception(f"无法打开红外视频文件: {self.infrared_file_path}")
            
            elif mode_index == 2:  # 热成像模式
                if self.thermal_file_path:
                    self.player_cap = cv2.VideoCapture(self.thermal_file_path)
                    if not self.player_cap.isOpened():
                        raise Exception(f"无法打开热成像视频文件: {self.thermal_file_path}")
            
            # 如果没有打开视频，直接返回
            if (not self.player_cap and not self.player_cap_thermal):
                return
            
            # 获取视频信息
            fps = 25.0  # 默认帧率
            if self.player_cap:
                fps_value = self.player_cap.get(cv2.CAP_PROP_FPS)
                if fps_value > 0:
                    fps = fps_value
            
            # 设置定时器间隔
            interval = int(1000 / fps)  # 毫秒
            self.player_timer.setInterval(interval)
            
            # 启动定时器
            self.player_timer.start()
            
            self.player_mode = True
            self.statistic_msg("普通播放模式已启动")
            
        except Exception as e:
            print(f"启动普通播放器模式时出错: {e}")
            MessageBox.warning(self, "错误", f"启动普通播放器时出错: {e}", buttons=MessageBox.Ok)
            self.stop_player()
            
    def stop_player(self):
        """停止普通播放模式"""
        try:
            # 停止定时器
            if self.player_timer.isActive():
                self.player_timer.stop()
            
            # 释放视频资源
            if self.player_cap:
                self.player_cap.release()
                self.player_cap = None
                
            if self.player_cap_thermal:
                self.player_cap_thermal.release()
                self.player_cap_thermal = None
                
            # 清空视频显示
            if hasattr(self.ui, 'infrared_video_label') and not self.is_playing:
                self.ui.infrared_video_label.clear()
                self.ui.infrared_video_label.setText("红外输入")
                
            if hasattr(self.ui, 'thermal_video_label') and not self.is_playing:
                self.ui.thermal_video_label.clear()
                self.ui.thermal_video_label.setText("热成像输入")
                
            if hasattr(self.ui, 'out_video') and not self.is_playing:
                self.ui.out_video.clear()
                self.ui.out_video.setText("处理结果")
                
        except Exception as e:
            print(f"停止普通播放器模式时出错: {e}")

    # ... (rest of the methods if needed) ---

    def save_settings(self):
        """保存当前设置到配置文件"""
        config_file = 'config/setting.json'
        # 确保目录存在
        os.makedirs(os.path.dirname(config_file), exist_ok=True)
        config = dict()
        
        try:
            config['iou'] = self.ui.iouSpinBox.value()
            config['conf'] = self.ui.confSpinBox.value()
            config['rate'] = self.ui.rateSpinBox.value()
            config['check'] = 1 if self.ui.checkBox.isChecked() else 0
            config['savecheck'] = 1 if self.ui.saveCheckBox.isChecked() else 0
            config['play_speed'] = self.det_thread.play_speed
            config['dehaze'] = 1 if self.ui.dehazeCheckBox.isChecked() else 0
            
            # 将配置转为JSON并保存
            config_json = json.dumps(config, indent=4)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(config_json)
            print(f"Settings saved to {config_file}")
        except AttributeError as ae:
            print(f"Error saving settings: Missing UI attribute? {ae}")
        except Exception as e:
            print(f"Error saving settings: {e}")

    def create_show_statistic_method(self):
        def show_statistic(statistic_dic):
            """显示检测结果统计信息"""
            try:
                if hasattr(self.ui, 'resultWidget'):
                    # 清空现有结果
                    self.ui.resultWidget.clear()
                    
                    # 对结果按数量排序
                    statistic_dic = dict(sorted(statistic_dic.items(), key=lambda x: x[1], reverse=True))
                    
                    # 计算总数
                    total_count = sum(statistic_dic.values())
                    
                    # 添加总计条目
                    if total_count > 0:
                        self.ui.resultWidget.addItem(f"总计: {total_count}个目标")
                        
                        # 添加各类别条目
                        for cls_name, count in statistic_dic.items():
                            if count > 0:  # 只显示检测到的类别
                                self.ui.resultWidget.addItem(f"{cls_name}: {count}个")
                else:
                        self.ui.resultWidget.addItem("未检测到目标")
                    
                # 更新状态栏显示
                if hasattr(self.ui, 'statistic_label'):
                    if total_count > 0:
                        self.ui.statistic_label.setText(f"检测到 {total_count} 个目标")
                    else:
                        self.ui.statistic_label.setText("未检测到目标")
                    
            except Exception as e:
                print(f"显示统计信息时出错: {e}")
                if hasattr(self.ui, 'resultWidget'):
                    self.ui.resultWidget.clear()
                    self.ui.resultWidget.addItem(f"统计数据显示错误: {e}")
                    
        return show_statistic

    # --- 添加视频标签点击事件处理函数 ---
    def on_infrared_video_clicked(self):
        """点击红外视频区域导入红外视频"""
        try:
            if self.is_playing:
                return  # 如果正在播放检测结果，忽略点击
            
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择红外视频文件", ".", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
            )
            if file_path:
                self.infrared_file_path = file_path
                self.ui.infraredPathEdit.setText(os.path.basename(file_path))
                
                # 停止现有的播放
                self.stop_player()
                
                # 开始播放，当前模式下的视频
                self.start_player()
                
                # 更新按钮状态
                self.check_run_button_state()
                self.statistic_msg(f"已加载红外视频: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"导入红外视频时出错: {e}")
            MessageBox.warning(self, "错误", f"导入红外视频时出错: {e}", buttons=MessageBox.Ok)

    def on_thermal_video_clicked(self):
        """点击热成像视频区域导入热成像视频"""
        try:
            if self.is_playing:
                return  # 如果正在播放检测结果，忽略点击
            
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择热成像视频文件", ".", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
            )
            if file_path:
                self.thermal_file_path = file_path
                self.ui.thermalPathEdit.setText(os.path.basename(file_path))
                
                # 停止现有的播放
                self.stop_player()
                
                # 开始播放，当前模式下的视频
                self.start_player()
                
                # 更新按钮状态
                self.check_run_button_state()
                self.statistic_msg(f"已加载热成像视频: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"导入热成像视频时出错: {e}")
            MessageBox.warning(self, "错误", f"导入热成像视频时出错: {e}", buttons=MessageBox.Ok)

# Ensure DetThread's process_frame and run methods handle the input_mode correctly
# Ensure win.py defines the necessary widgets with the expected object names

if __name__ == "__main__":
    app = QApplication(sys.argv)
    myWin = MainWindow()
    try:
        with open("style/style.qss", "r", encoding="utf-8") as f:
            style_sheet = f.read()
            app.setStyleSheet(style_sheet)
            print("Stylesheet style/style.qss applied.")
    except FileNotFoundError:
        print("Stylesheet file not found: style/style.qss. Using default style.")
    except Exception as e:
        print(f"Error loading stylesheet: {e}")

    myWin.resize(1200, 800)
    myWin.show()
    sys.exit(app.exec_())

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
        self.weights = './yolov5s.pt'          # 模型权重文件路径
        self.current_weight = './yolov5s.pt'   # 当前使用的模型权重文件路径
        self.source = '0'                      # Main data source (e.g., infrared)
        self.source_thermal = None             # Secondary data source (e.g., thermal)
        self.input_mode = 0                    # 0: Dual File, 1: Infrared File, 2: Thermal File
        self.conf_thres = 0.25                 # 置信度阈值
        self.iou_thres = 0.45                  # IOU阈值
        self.jump_out = False                  # 跳出循环标志
        self.is_continue = True                # 继续/暂停标志
        self.percent_length = 1000             # 进度条长度
        self.save_fold = './result'            # 保存结果的文件夹路径
        self.play_speed = 1.0
        self.current_frame = 0
        self.seek_frame = -1
        self.original_fps = 25.0
        self.vid_cap = None         # VideoCapture for main source
        self.vid_cap_thermal = None # VideoCapture for thermal source
        self.enable_dehazing = False
        self.rate = 10 # Delay rate (example, needs proper setting)
        self.rate_check = False # Delay enabled flag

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
        """导向滤波，用于优化透射率图
        
        Args:
            I: 导向图像（通常为原图的灰度版本）
            p: 需要滤波的图像（通常为待优化的透射率图）
            r: 窗口半径
            eps: 正则化参数
            
        Returns:
            优化后的透射率图
        """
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
                         im0s_dehazed = self.dehaze(im0s_main)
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
            if self.out:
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
        """处理视频帧并返回处理后的帧"""
        try:
            # 使用当前加载的模型进行推理
            device = select_device('')
            model = attempt_load(self.weights, map_location=device)
            imgsz = 640
            
            # 预处理图像
            img = frame.copy()
            img_size = img.shape[:2]
            img = cv2.resize(img, (imgsz, imgsz))
            img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
            img = np.ascontiguousarray(img)
            img = torch.from_numpy(img).to(device)
            img = img.float() / 255.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)
            
            # 推理
            pred = model(img)[0]
            
            # 应用NMS
            pred = non_max_suppression(
                pred, self.conf_thres, self.iou_thres, None, False)
            
            # 处理检测结果
            for i, det in enumerate(pred):
                im0 = frame.copy()
                names = model.module.names if hasattr(model, 'module') else model.names
                annotator = Annotator(im0, line_width=3, example=str(names))
                
                if len(det):
                    # 将检测框从模型输入尺寸缩放到原始图像尺寸
                    det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()
                    
                    # 绘制检测结果
                    for *xyxy, conf, cls in reversed(det):
                        c = int(cls)
                        label = f'{names[c]} {conf:.2f}'
                        annotator.box_label(xyxy, label, color=colors(c, True))
                
                return annotator.result()
            
            return frame
        except Exception as e:
            print(f"处理帧时出错: {e}")
            return frame


class MainWindow(QMainWindow, DUi_mainWindow):
    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        self.setupUi(self)
        self.m_flag = False
        self.setWindowFlags(Qt.CustomizeWindowHint | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.m_Position = None

        self.det_thread = DetThread()
        self.load_setting()

        self.infrared_file_path = None
        self.thermal_file_path = None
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
        self.runButton.clicked.connect(self.run_or_continue)
        self.stopButton.clicked.connect(self.stop)
        self.exportButton.clicked.connect(self.export_video)
        self.speedComboBox.currentIndexChanged.connect(lambda: self.change_speed(self.speedComboBox.currentText()))
        self.infraredBrowseButton.clicked.connect(self.open_infrared_file)
        self.thermalBrowseButton.clicked.connect(self.open_thermal_file)

        # Settings connections
        self.iouSlider.valueChanged.connect(lambda x: self.change_val(x, 'iouSlider'))
        self.confSlider.valueChanged.connect(lambda x: self.change_val(x, 'confSlider'))
        self.iouSpinBox.valueChanged.connect(lambda x: self.change_val(x, 'iouSpinBox'))
        self.confSpinBox.valueChanged.connect(lambda x: self.change_val(x, 'confSpinBox'))
        self.rateSlider.valueChanged.connect(lambda x: self.change_val(x, 'rateSlider'))
        self.rateSpinBox.valueChanged.connect(lambda x: self.change_val(x, 'rateSpinBox'))
        self.checkBox.clicked.connect(self.checkrate)
        self.saveCheckBox.clicked.connect(self.is_save)
        self.dehazeCheckBox.stateChanged.connect(self.dehaze_state_changed)
        
        # Progress bar connections
        self.progressBar.sliderPressed.connect(self.on_progress_pressed)
        self.progressBar.sliderReleased.connect(self.on_progress_released)
        
        # Window control connections
        self.closeButton.clicked.connect(self.closeEvent)
        self.maxButton.clicked.connect(self.max_or_restore)
        self.minButton.clicked.connect(self.showMinimized)
        
        # Connect Input Mode ComboBox
        if hasattr(self, 'inputModeComboBox'):
            # 断开之前可能的连接以避免重复
            try:
                self.inputModeComboBox.currentIndexChanged.disconnect()
            except:
                pass
            # 重新连接信号
            self.inputModeComboBox.currentIndexChanged.connect(self.handle_input_mode_change)
            print("输入模式下拉框信号已连接")

        # Connect DetThread signals (excluding plot)
        self.det_thread.send_msg.connect(self.show_msg)
        self.det_thread.raw_img.connect(lambda x: self.show_image(x, self.infrared_video_label))
        self.det_thread.thermal_raw_img.connect(lambda x: self.show_image(x, self.thermal_video_label))
        self.det_thread.out_img.connect(lambda x: self.show_image(x, self.out_video))
        self.det_thread.send_percent.connect(self.update_progress)
        self.det_thread.send_fps.connect(self.update_fps)

        # Initialize UI elements
        self.progressBar.setMinimum(0)
        self.progressBar.setMaximum(self.det_thread.percent_length)
        self.progressBar.setValue(0)
        self.exportButton.setEnabled(False)
        self.stopButton.setEnabled(False)
        self.infrared_video_label.setText("红外输入")
        self.thermal_video_label.setText("热成像输入")
        self.out_video.setText("处理结果")

        # 初始化输入模式下拉框
        if hasattr(self, 'inputModeComboBox'):
            self.inputModeComboBox.clear()
            self.inputModeComboBox.addItem("双路文件")
            self.inputModeComboBox.addItem("红外文件")
            self.inputModeComboBox.addItem("热成像文件")
            self.inputModeComboBox.setEnabled(True)
            self.inputModeComboBox.setVisible(True)
            print("输入模式下拉框已初始化")
            
        # 创建底部开始运行按钮
        self.create_start_button()
        
        # 修复显示问题 - 扩大滑动模块和数值标签的宽度
        self.fix_slider_number_display()

        # Set initial UI state based on default input mode AFTER connecting the signal
        self.handle_input_mode_change(self.inputModeComboBox.currentIndex())
        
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
        mode_index = self.inputModeComboBox.currentIndex() if hasattr(self, 'inputModeComboBox') else 0
        
        has_valid_input = False
        if mode_index == 0:  # 双路模式
            has_valid_input = bool(self.infrared_file_path and self.thermal_file_path)
            if not has_valid_input:
                MessageBox.warning(self, "警告", "双路模式下请同时选择红外和热成像视频文件！", buttons=MessageBox.Ok)
        elif mode_index == 1:  # 红外模式
            has_valid_input = bool(self.infrared_file_path)
            if not has_valid_input:
                MessageBox.warning(self, "警告", "红外模式下请选择视频文件！", buttons=MessageBox.Ok)
        elif mode_index == 2:  # 热成像模式
            has_valid_input = bool(self.thermal_file_path)
            if not has_valid_input:
                MessageBox.warning(self, "警告", "热成像模式下请选择视频文件！", buttons=MessageBox.Ok)
                
        if has_valid_input:
            # 模拟点击运行按钮
            if not self.is_playing:
                self.runButton.setChecked(True)
                self.run_or_continue()
                self.startButton.setText("正在处理...")
                self.startButton.setEnabled(False)
            else:
                MessageBox.information(self, "提示", "处理已在进行中", buttons=MessageBox.Ok)
    
    def fix_slider_number_display(self):
        """修复滑动模块数值显示不完整的问题"""
        try:
            # 修改SpinBox宽度确保数值显示完整
            if hasattr(self, 'confSpinBox'):
                self.confSpinBox.setMinimumWidth(60)
                self.confSpinBox.setMaximumWidth(80)
            if hasattr(self, 'iouSpinBox'):
                self.iouSpinBox.setMinimumWidth(60)
                self.iouSpinBox.setMaximumWidth(80)
            if hasattr(self, 'rateSpinBox'):
                self.rateSpinBox.setMinimumWidth(60)
                self.rateSpinBox.setMaximumWidth(80)
                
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
                self.iouSpinBox.setValue(config['iou'])
                self.iouSlider.setValue(int(config['iou'] * 100))
                
            # 设置置信度阈值
            if 'conf' in config:
                self.confSpinBox.setValue(config['conf'])
                self.confSlider.setValue(int(config['conf'] * 100))
                
            # 设置速率
            if 'rate' in config:
                self.rateSpinBox.setValue(config['rate'])
                self.rateSlider.setValue(config['rate'])
                
            # 设置复选框状态
            if 'check' in config:
                self.checkBox.setChecked(config['check'] == 1)
                
            # 设置保存复选框状态
            if 'savecheck' in config:
                self.saveCheckBox.setChecked(config['savecheck'] == 1)
                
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
            if hasattr(self, 'comboBox'):
                self.comboBox.clear()
                self.comboBox.addItems(self.pt_list)
                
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
        """处理输入模式的变化"""
        try:
            print(f"输入模式改变为: {index}")
            # 根据模式重置UI
            self.reset_ui_for_mode_change()
            
            # 获取下拉框中选中的项目
            # 0: 双路文件, 1: 红外文件, 2: 热成像文件
            if index == 0:  # 双路文件
                print("设置为双路文件模式")
                self.infraredPathLineEdit.setEnabled(True)
                self.thermalPathLineEdit.setEnabled(True)
                self.infraredBrowseButton.setEnabled(True)
                self.thermalBrowseButton.setEnabled(True)
                self.infraredPathLineEdit.setVisible(True)
                self.thermalPathLineEdit.setVisible(True)
                self.infraredBrowseButton.setVisible(True)
                self.thermalBrowseButton.setVisible(True)
                self.det_thread.input_mode = 0
                
                # 设置导入按钮
                if hasattr(self, 'import_ir_button'):
                    self.import_ir_button.setVisible(True)
                    self.import_ir_button.setText("导入红外视频")
                if hasattr(self, 'import_thermal_button'):
                    self.import_thermal_button.setVisible(True)
                    self.import_thermal_button.setText("导入热成像视频")
                    
            elif index == 1:  # 红外文件
                print("设置为红外文件模式")
                self.infraredPathLineEdit.setEnabled(True)
                self.thermalPathLineEdit.setEnabled(False)
                self.infraredBrowseButton.setEnabled(True)
                self.thermalBrowseButton.setEnabled(False)
                self.infraredPathLineEdit.setVisible(True)
                self.thermalPathLineEdit.setVisible(False)
                self.infraredBrowseButton.setVisible(True)
                self.thermalBrowseButton.setVisible(False)
                self.det_thread.input_mode = 1
                
                # 设置导入按钮
                if hasattr(self, 'import_ir_button'):
                    self.import_ir_button.setVisible(True)
                    self.import_ir_button.setText("导入视频")
                if hasattr(self, 'import_thermal_button'):
                    self.import_thermal_button.setVisible(False)
                
            elif index == 2:  # 热成像文件
                print("设置为热成像文件模式")
                self.infraredPathLineEdit.setEnabled(True)
                self.thermalPathLineEdit.setEnabled(False)
                self.infraredBrowseButton.setEnabled(True)
                self.thermalBrowseButton.setEnabled(False)
                # 在热成像模式下，我们使用"红外"标签和按钮来处理热成像输入
                self.infraredPathLineEdit.setVisible(True)
                self.thermalPathLineEdit.setVisible(False)
                self.infraredBrowseButton.setVisible(True)
                self.thermalBrowseButton.setVisible(False)
                self.det_thread.input_mode = 2
                
                # 设置导入按钮
                if hasattr(self, 'import_ir_button'):
                    self.import_ir_button.setVisible(True)
                    self.import_ir_button.setText("导入热成像视频")
                if hasattr(self, 'import_thermal_button'):
                    self.import_thermal_button.setVisible(False)
            
            # 更新标签提示
            if hasattr(self, "infraredPathLabel"):
                if index == 0:
                    self.infraredPathLabel.setText("红外视频路径:")
                elif index == 1:
                    self.infraredPathLabel.setText("红外视频路径:")
                elif index == 2:
                    self.infraredPathLabel.setText("热成像视频路径:")
                    
            # 更新浏览按钮文本
            if hasattr(self, "infraredBrowseButton"):
                if index == 0:
                    self.infraredBrowseButton.setText("浏览...")
                elif index == 1:
                    self.infraredBrowseButton.setText("浏览...")
                elif index == 2:
                    self.infraredBrowseButton.setText("浏览...")
            
            # 更新视频标签区域
            if hasattr(self, "infrared_video_label"):
                if index == 0:
                    self.infrared_video_label.setText("红外输入")
                elif index == 1:
                    self.infrared_video_label.setText("红外输入")
                elif index == 2:
                    self.infrared_video_label.setText("热成像输入")
                    
            if hasattr(self, "thermal_video_label"):
                self.thermal_video_label.setVisible(index == 0)
                if index == 0:
                    self.thermal_video_label.setText("热成像输入")

            # 强调浏览按钮样式，让它们更加明显
            button_style = """
                QPushButton {
                    background-color: rgba(65, 173, 255, 0.5);
                    border: 2px solid rgba(65, 173, 255, 0.8);
                    border-radius: 5px;
                    color: white;
                    padding: 5px;
                    min-width: 80px;
                }
                QPushButton:hover {
                    background-color: rgba(65, 173, 255, 0.8);
                }
            """
            self.infraredBrowseButton.setStyleSheet(button_style)
            self.thermalBrowseButton.setStyleSheet(button_style)
            
            # 更新已有路径到检测线程
            if self.infrared_file_path:
                if index == 0 or index == 1:  # 双路或红外
                    self.det_thread.source = self.infrared_file_path
                elif index == 2:  # 热成像模式，红外路径实际上是热成像路径
                    self.det_thread.source = self.infrared_file_path
            
            if self.thermal_file_path and index == 0:  # 仅在双路模式使用热成像路径
                self.det_thread.source_thermal = self.thermal_file_path
            else:
                self.det_thread.source_thermal = None
                
            print(f"模式已更新为 {index}")
            
        except Exception as e:
            print(f"处理模式变化时出错: {e}")
            import traceback
            traceback.print_exc()

    # --- Updated check_run_button_state ---
    def check_run_button_state(self):
        """根据当前模式和文件选择启用/禁用运行按钮"""
        if not hasattr(self, 'inputModeComboBox') or not hasattr(self, 'runButton'):
            return

        mode_index = self.inputModeComboBox.currentIndex()
        enabled = False
        try:
            if mode_index == 0: # 双路文件
                enabled = bool(self.infrared_file_path and self.thermal_file_path)
            elif mode_index == 1: # 红外文件
                enabled = bool(self.infrared_file_path)
            elif mode_index == 2: # 热成像文件
                enabled = bool(self.thermal_file_path)
        except AttributeError:
            enabled = False

        self.runButton.setEnabled(enabled)

    # --- Updated reset_ui_for_mode_change ---
    def reset_ui_for_mode_change(self):
        """重置通用UI元素状态（进度条、标签、按钮），不清除文件路径。由模式更改调用。"""
        print("重置通用UI元素（模式更改）")
        try:
            if hasattr(self, 'progressBar'):
                self.progressBar.setValue(0)
            if hasattr(self, 'fps_label'):
                self.fps_label.setText("FPS: --")
            if hasattr(self, 'statistic_label'):
                self.statistic_label.setText("结果统计")

            if hasattr(self, 'runButton'):
                self.runButton.setChecked(False)
            self.is_playing = False

            # 如果线程正在运行，停止它
            if self.det_thread.isRunning():
                self.stop() # stop方法处理按钮状态
            else:
                # 如果未运行，确保按钮处于正确的闲置状态
                if hasattr(self, 'exportButton'):
                    self.exportButton.setEnabled(False)
                if hasattr(self, 'stopButton'):
                    self.stopButton.setEnabled(False)
                # 运行按钮状态将在reset后由check_run_button_state设置

            # 清除视频显示并设置占位符文本
            if hasattr(self, 'infrared_video_label'):
                self.infrared_video_label.clear()
                self.infrared_video_label.setText("红外输入")
            if hasattr(self, 'thermal_video_label'):
                self.thermal_video_label.clear()
                self.thermal_video_label.setText("热成像输入")
            if hasattr(self, 'out_video'):
                self.out_video.clear()
                self.out_video.setText("处理结果")
        except Exception as e:
            print(f"重置UI元素时出错: {e}")
        
        # 注释掉的图表重置
        # if hasattr(self, 'reset_plot'): self.reset_plot()

    # --- Updated file open methods ---
    def open_infrared_file(self):
        mode_index = self.inputModeComboBox.currentIndex() if hasattr(self, 'inputModeComboBox') else 0
        
        # 根据模式设置对话框标题
        if mode_index == 0:  # 双路模式
            dialog_title = "选择红外视频文件"
        else:  # 红外单路模式
            dialog_title = "选择视频文件"
            
        filePath, _ = QFileDialog.getOpenFileName(self, dialog_title, ".", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)")
        if filePath:
            self.infrared_file_path = filePath
            self.infraredPathEdit.setText(os.path.basename(filePath))
            print(f"视频文件已选择: {self.infrared_file_path}")
            self.check_run_button_state()

    def open_thermal_file(self):
        mode_index = self.inputModeComboBox.currentIndex() if hasattr(self, 'inputModeComboBox') else 0
        
        # 根据模式设置对话框标题
        if mode_index == 0:  # 双路模式
            dialog_title = "选择热成像视频文件"
        else:  # 热成像单路模式
            dialog_title = "选择视频文件"
            
        filePath, _ = QFileDialog.getOpenFileName(self, dialog_title, ".", "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)")
        if filePath:
            self.thermal_file_path = filePath
            self.thermalPathEdit.setText(os.path.basename(filePath))
            print(f"视频文件已选择: {self.thermal_file_path}")
            self.check_run_button_state()

    # --- Updated run_or_continue ---
    def run_or_continue(self):
        run_triggered_by_button = self.runButton.isChecked()

        if run_triggered_by_button: # User wants to PLAY/RESUME
            mode_index = self.inputModeComboBox.currentIndex()
            self.det_thread.input_mode = mode_index

            valid_input = False
            source_display = "未知"
            # --- Input Validation ---
            if mode_index == 0:
                if self.infrared_file_path and self.thermal_file_path:
                    self.det_thread.source = self.infrared_file_path
                    self.det_thread.source_thermal = self.thermal_file_path
                    valid_input = True
                    source_display = f"IR: {os.path.basename(self.infrared_file_path)}, Thermal: {os.path.basename(self.thermal_file_path)}"
                else:
                    MessageBox.warning(self, "警告", "双路模式下请同时选择红外和热成像视频文件！", buttons=MessageBox.Ok)
            elif mode_index == 1:
                if self.infrared_file_path:
                    self.det_thread.source = self.infrared_file_path
                    self.det_thread.source_thermal = None
                    valid_input = True
                    source_display = f"IR: {os.path.basename(self.infrared_file_path)}"
                else:
                    MessageBox.warning(self, "警告", "红外模式下请选择红外视频文件！", buttons=MessageBox.Ok)
            elif mode_index == 2:
                if self.thermal_file_path:
                    self.det_thread.source = self.thermal_file_path
                    self.det_thread.source_thermal = None
                    valid_input = True
                    source_display = f"Thermal: {os.path.basename(self.thermal_file_path)}"
                else:
                    MessageBox.warning(self, "警告", "热成像模式下请选择热成像视频文件！", buttons=MessageBox.Ok)
            else:
                MessageBox.warning(self, "警告", "未知的输入模式！", buttons=MessageBox.Ok)

            # --- Start/Resume Thread (if valid) ---
            if valid_input:
                self.inputModeComboBox.setEnabled(False)
                self.infraredBrowseButton.setEnabled(False)
                self.thermalBrowseButton.setEnabled(False)
                self.comboBox.setEnabled(False)
                self.dehazeCheckBox.setEnabled(False)
                self.saveCheckBox.setEnabled(False)
                self.exportButton.setEnabled(False)
                self.stopButton.setEnabled(True)

                self.det_thread.jump_out = False
                self.det_thread.is_continue = True
                self.det_thread.weights = os.path.join("pt", self.comboBox.currentText())
                self.det_thread.current_weight = self.det_thread.weights
                self.det_thread.enable_dehazing = self.dehazeCheckBox.isChecked()
                self.det_thread.conf_thres = self.confSpinBox.value()
                self.det_thread.iou_thres = self.iouSpinBox.value()
                self.is_save() # Ensure save_fold is set in thread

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
                self.runButton.setChecked(False) # Revert button state if input invalid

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
                self.inputModeComboBox.setEnabled(True)
                self.infraredBrowseButton.setEnabled(True)
                self.thermalBrowseButton.setEnabled(True)
                self.comboBox.setEnabled(True)
                self.dehazeCheckBox.setEnabled(True)
                self.saveCheckBox.setEnabled(True)
                self.exportButton.setEnabled(True)
                self.stopButton.setEnabled(True)

                # Update UI visibility and run button state
                self.handle_input_mode_change(self.inputModeComboBox.currentIndex())

    # --- Updated stop ---
    def stop(self):
        print("Stop triggered.")
        if self.det_thread.isRunning():
            self.det_thread.jump_out = True
            self.det_thread.quit()
            if not self.det_thread.wait(500):
                print("Warning: Detection thread did not stop gracefully.")

        self.is_playing = False
        self.runButton.setChecked(False)

        # Re-enable controls for stopped state
        self.inputModeComboBox.setEnabled(True)
        self.infraredBrowseButton.setEnabled(True)
        self.thermalBrowseButton.setEnabled(True)
        self.comboBox.setEnabled(True)
        self.dehazeCheckBox.setEnabled(True)
        self.saveCheckBox.setEnabled(True)
        self.exportButton.setEnabled(True) # Allow export when stopped
        self.stopButton.setEnabled(False)

        # Update UI visibility and run button state for current mode
        self.handle_input_mode_change(self.inputModeComboBox.currentIndex())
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
        if hasattr(self, 'statistic_label'):
            self.statistic_label.setText(msg)
        print(f"统计信息: {msg}")

    # --- Updated show_msg ---
    def show_msg(self, msg):
        """处理从线程接收到的消息"""
        print(f"线程消息: {msg}")
        is_finished_or_error = msg in ["已完成", "停止", "Finished"] or msg.startswith("Error:")

        self.statistic_msg(msg)

        if is_finished_or_error:
            self.is_playing = False
            self.runButton.setChecked(False)

            # 重置"开始运行"按钮状态
            if hasattr(self, 'startButton'):
                self.startButton.setText("开始运行")
                self.startButton.setEnabled(True)

            # Re-enable controls
            self.inputModeComboBox.setEnabled(True)
            self.infraredBrowseButton.setEnabled(True)
            self.thermalBrowseButton.setEnabled(True)
            self.comboBox.setEnabled(True)
            self.dehazeCheckBox.setEnabled(True)
            self.saveCheckBox.setEnabled(True)
            self.stopButton.setEnabled(False)
            self.exportButton.setEnabled(msg != "停止") # Enable export on normal finish/error

            # Update UI visibility and run button state
            self.handle_input_mode_change(self.inputModeComboBox.currentIndex())

    # --- Updated closeEvent ---
    def closeEvent(self, event=None):
        print("Close event triggered.")
        self.stop() # Ensure thread is stopped cleanly

        config_file = 'config/setting.json'
        os.makedirs(os.path.dirname(config_file), exist_ok=True)
        config = dict()
        try:
            config['iou'] = self.iouSpinBox.value()
            config['conf'] = self.confSpinBox.value()
            config['rate'] = self.rateSpinBox.value()
            config['check'] = 1 if self.checkBox.isChecked() else 0
            config['savecheck'] = 1 if self.saveCheckBox.isChecked() else 0

            config_json = json.dumps(config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(config_json)
            print(f"Settings saved to {config_file}")
        except AttributeError as ae:
            print(f"Error saving settings: Missing UI attribute? {ae}")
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
            self.confSlider.setValue(int(x * 100))
        elif flag == 'confSlider':
            self.confSpinBox.setValue(x / 100)
        elif flag == 'iouSpinBox':
            self.iouSlider.setValue(int(x * 100))
        elif flag == 'iouSlider':
            self.iouSpinBox.setValue(x / 100)
        elif flag == 'rateSpinBox':
            self.rateSlider.setValue(x)
        elif flag == 'rateSlider':
            self.rateSpinBox.setValue(x)

    def is_save(self):
        """设置是否保存检测结果"""
        if self.saveCheckBox.isChecked():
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
        if self.checkBox.isChecked():
            self.det_thread.rate_check = True
            self.rateSlider.setEnabled(True)
            self.rateSpinBox.setEnabled(True)
            self.statistic_msg(f"帧率延迟已启用: {self.rateSpinBox.value()}ms")
        else:
            self.det_thread.rate_check = False
            self.rateSlider.setEnabled(False)
            self.rateSpinBox.setEnabled(False)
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
        """修改视频播放速度"""
        try:
            speed = float(speed_text.rstrip('x'))
            self.det_thread.play_speed = speed
            print(f"播放速度设置为 {speed}x")
        except ValueError:
            print(f"无效的速度值: {speed_text}")
            self.det_thread.play_speed = 1.0

    def on_progress_pressed(self):
        """进度条按下事件"""
        self.is_seeking = True
        if self.det_thread.isRunning():
            self.det_thread.is_continue = False

    def on_progress_released(self):
        """进度条释放事件"""
        self.is_seeking = False
        if self.det_thread.isRunning():
            # 计算要跳转的帧
            seek_percent = self.progressBar.value() / self.progressBar.maximum()
            total_frames = self.det_thread.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)
            seek_frame = int(seek_percent * total_frames)
            
            # 设置跳转帧
            self.det_thread.seek_frame = seek_frame
            self.det_thread.is_continue = True
            print(f"跳转到帧: {seek_frame} / {total_frames}")

    def update_progress(self, percent):
        """更新进度条"""
        if not self.is_seeking:
            self.progressBar.setValue(percent)

    def update_fps(self, fps_text):
        """更新FPS显示"""
        self.fps_label.setText(fps_text)

    # --- 添加窗口控制和鼠标事件相关方法 ---
    def max_or_restore(self):
        """最大化或恢复窗口大小"""
        if self.isMaximized():
            self.showNormal()
            icon = QIcon()
            icon.addPixmap(QPixmap(":/img/icon/最大化.png"), QIcon.Normal, QIcon.Off)
            self.maxButton.setIcon(icon)
            print("窗口恢复正常大小")
        else:
            self.showMaximized()
            icon = QIcon()
            icon.addPixmap(QPixmap(":/img/icon/恢复.png"), QIcon.Normal, QIcon.Off)
            self.maxButton.setIcon(icon)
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
            background_label = self.findChild(QtWidgets.QLabel, "background_label")
            if background_label:
                background_label.setGeometry(0, 0, self.width(), self.height())
                print(f"已调整背景标签大小: {self.width()}x{self.height()}")
            
            # 查找主内容区域
            central_widget = self.centralWidget()
            if central_widget:
                # 设置样式确保填充
                central_widget.setStyleSheet("background-color: rgba(13, 27, 42, 0.9);")
                
            # 确保所有GroupBox填充其容器
            for child in self.findChildren(QtWidgets.QGroupBox):
                if child.objectName() != "groupBox" and not child.objectName().startswith("placeholder_"):
                    child.setStyleSheet("background-color: rgba(13, 27, 42, 0.85);")
        except Exception as e:
            print(f"调整背景时出错: {e}")

    def show_image(self, img_src, label):
        """在标签控件上显示图像"""
        try:
            if img_src is None:
                return
                
            # 转换图像格式
            rgb_image = cv2.cvtColor(img_src, cv2.COLOR_BGR2RGB)
            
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
        except Exception as e:
            print(f"显示图像时出错: {e}")

    # ... (rest of the methods if needed) ---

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

'''
这段代码实现了一个基于PyQt5和YOLOv5的实时目标检测应用。主要功能包括：
1. ** 界面设计**：使用PyQt5创建主窗口，包含按钮、进度条、标签等控件。
2. ** 模型加载与推理**：通过`DetThread`类在后台线程中加载YOLOv5模型并进行推理，支持本地视频、摄像头和RTSP流。
3. ** 结果显示**：将检测结果实时显示在界面上，并统计检测到的目标数量。
4. ** 配置管理**：自动搜索模型文件，保存和加载用户设置。
'''

from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMenu, QAction, QMessageBox
from main_win.win import Ui_mainWindow
from PyQt5.QtCore import Qt, QPoint, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QIcon

import sys
import os
import json
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import os
import time
import cv2
import pyqtgraph as pg  # Import pyqtgraph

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
from collections import deque # Import deque for efficient data storage
import random # For assigning random colors


class DetThread(QThread):
    send_img = pyqtSignal(np.ndarray)
    send_raw = pyqtSignal(np.ndarray)
    send_statistic = pyqtSignal(dict)
    # 发送消息信号：detecting/pause/stop/finished/error msg
    send_msg = pyqtSignal(str)
    send_percent = pyqtSignal(int)
    send_fps = pyqtSignal(str)
    raw_img = pyqtSignal(np.ndarray)
    out_img = pyqtSignal(np.ndarray)
    progress = pyqtSignal(int)
    fps = pyqtSignal(float)

    def __init__(self):
        super(DetThread, self).__init__()
        self.weights = './yolov5s.pt'          # 模型权重文件路径
        self.current_weight = './yolov5s.pt'   # 当前使用的模型权重文件路径
        self.source = '0'                      # 数据源，默认为摄像头（0）
        self.conf_thres = 0.25                 # 置信度阈值
        self.iou_thres = 0.45                  # IOU阈值
        self.jump_out = False                  # 跳出循环标志
        self.is_continue = True                # 继续/暂停标志
        self.percent_length = 1000             # 进度条长度
        self.save_fold = './result'            # 保存结果的文件夹路径
        self.play_speed = 1.0
        self.current_frame = 0
        self.seek_frame = -1  # Add attribute for seeking
        self.original_fps = 25.0  # Add attribute for original FPS, default 25
        self.vid_cap = None  # Initialize vid_cap

    @torch.no_grad()
    def run(self,
            imgsz=640,  # inference size (pixels)
            max_det=1000,  # maximum detections per image
            device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
            view_img=True,  # show results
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
            model = attempt_load(
                self.weights, map_location=device)  # load FP32 model
            num_params = 0
            for param in model.parameters():
                num_params += param.numel()
            stride = int(model.stride.max())  # model stride
            imgsz = check_img_size(imgsz, s=stride)  # check image size
            names = model.module.names if hasattr(
                model, 'module') else model.names  # get class names
            if half:
                model.half()  # to FP16

            # Dataloader
            if self.source.isnumeric() or self.source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://')):
                view_img = check_imshow()
                cudnn.benchmark = True  # set True to speed up constant image size inference
                dataset = LoadWebcam(
                    self.source, img_size=imgsz, stride=stride)
                # bs = len(dataset)  # batch_size
            else:
                dataset = LoadImages(
                    self.source, img_size=imgsz, stride=stride)

            # Run inference
            if device.type != 'cpu':
                model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(
                    next(model.parameters())))  # run once
            count = 0
            jump_count = 0
            self.current_frame = 0  # Reset frame count on run start
            dataset = iter(dataset)

            while True:
                if self.jump_out:
                    if self.vid_cap:  # Release capture object if it exists
                        self.vid_cap.release()
                    self.send_percent.emit(0)
                    self.send_msg.emit('Stop')
                    if hasattr(self, 'out') and self.out:  # Check if 'out' exists before releasing
                        self.out.release()
                    break
                # change model
                if self.current_weight != self.weights:
                    # Load model
                    model = attempt_load(
                        self.weights, map_location=device)  # load FP32 model
                    num_params = 0
                    for param in model.parameters():
                        num_params += param.numel()
                    stride = int(model.stride.max())  # model stride
                    imgsz = check_img_size(imgsz, s=stride)  # check image size
                    names = model.module.names if hasattr(
                        model, 'module') else model.names  # get class names
                    if half:
                        model.half()  # to FP16
                    # Run inference
                    if device.type != 'cpu':
                        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(
                            next(model.parameters())))  # run once
                    self.current_weight = self.weights
                if self.is_continue:
                    # --- Seeking Logic ---
                    if self.seek_frame != -1:
                        if self.vid_cap:
                            # Seek to the requested frame
                            self.vid_cap.set(cv2.CAP_PROP_POS_FRAMES, self.seek_frame)
                            count = self.seek_frame  # Update frame counter to match seek position
                            print(f"Seeking to frame: {self.seek_frame}")
                        else:
                            print("Warning: Cannot seek, video capture object not available.")
                        self.seek_frame = -1  # Reset seek request
                        # We need to fetch the next frame after seeking
                        try:
                            path, img, im0s, vid_cap_ref = next(dataset)
                            if vid_cap_ref:  # Store the capture object if returned by dataset
                                self.vid_cap = vid_cap_ref
                        except StopIteration:
                            print("End of video reached after seek.")
                            self.jump_out = True  # Stop if end of video
                            continue
                        except Exception as e:
                            print(f"Error fetching frame after seek: {e}")
                            self.jump_out = True  # Stop on error
                            continue

                    # --- Frame Fetching & FPS Setup ---
                    frame_start_time = time.time()  # Record time before processing
                    try:
                        path, img, im0s, vid_cap_ref = next(dataset)
                        if vid_cap_ref:  # Store the capture object if returned by dataset
                            self.vid_cap = vid_cap_ref
                            # Get original FPS once
                            if count == 0 and self.vid_cap.isOpened():  # Check if opened
                                fps_read = self.vid_cap.get(cv2.CAP_PROP_FPS)
                                if fps_read and fps_read > 0:
                                    self.original_fps = fps_read
                                    print(f"Original video FPS: {self.original_fps}")
                                else:
                                    print(f"Warning: Could not read valid FPS (read: {fps_read}), using default {self.original_fps}")
                                    self.original_fps = 25.0  # Fallback default

                    except StopIteration:
                        print("End of video reached.")
                        self.send_percent.emit(self.percent_length)  # Ensure progress bar reaches end
                        self.send_msg.emit('已完成')
                        if hasattr(self, 'out') and self.out:
                            self.out.release()
                        self.jump_out = True  # Signal to stop the loop
                        continue  # Skip rest of the loop
                    except Exception as e:
                        print(f"Error fetching next frame: {e}")
                        self.send_msg.emit(f'Error: {e}')
                        self.jump_out = True  # Signal to stop the loop
                        continue  # Skip rest of the loop

                    count += 1
                    self.current_frame = count  # Update internal frame count

                    # Calculate and emit progress percentage
                    if self.vid_cap and self.vid_cap.isOpened():
                        total_frames = int(self.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        if total_frames > 0:
                            percent = int((count / total_frames) * self.percent_length)
                            self.send_percent.emit(percent)
                        else:  # Handle case where total frames is 0 or unavailable
                            # Maybe estimate based on time for streams? Or just show indeterminate.
                            # For now, don't update percentage if total_frames is invalid.
                            pass
                    else:  # Handle non-video sources (images, webcam)
                        # For single images or webcam, progress might not be meaningful
                        # Maybe set to max immediately for images?
                        if not isinstance(dataset, (LoadWebcam)):  # If it's not webcam (likely images)
                            self.send_percent.emit(self.percent_length)

                    statistic_dic = {name: 0 for name in names}
                    img = torch.from_numpy(img).to(device)
                    img = img.half() if half else img.float()  # uint8 to fp16/32
                    img /= 255.0  # 0 - 255 to 0.0 - 1.0
                    if img.ndimension() == 3:
                        img = img.unsqueeze(0)

                    pred = model(img, augment=augment)[0]

                    # Apply NMS
                    pred = non_max_suppression(
                        pred, self.conf_thres, self.iou_thres, classes, agnostic_nms, max_det=max_det)
                    # Process detections
                    for i, det in enumerate(pred):  # detections per image
                        im0 = im0s.copy()
                        annotator = Annotator(
                            im0, line_width=line_thickness, example=str(names))
                        if len(det):
                            # Rescale boxes from img_size to im0 size
                            det[:, :4] = scale_coords(
                                img.shape[2:], det[:, :4], im0.shape).round()
                            det = det[det[:, 5] == 0]  # Filter for persons only (class 0)
                            # Write results
                            for *xyxy, conf, cls in reversed(det):
                                c = int(cls)  # integer class
                                statistic_dic[names[c]] += 1
                                label = None if hide_labels else (
                                    names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                                annotator.box_label(
                                    xyxy, label, color=colors(c, True))

                    im0_processed = annotator.result()  # Get processed image

                    # --- Emit Signals ---
                    self.send_img.emit(im0_processed)  # Send processed image
                    # Ensure im0s is the correct raw frame (handle potential list from dataset)
                    raw_frame_to_send = im0s[0] if isinstance(im0s, list) else im0s
                    if isinstance(raw_frame_to_send, np.ndarray):
                        self.send_raw.emit(raw_frame_to_send)  # Send raw image
                    self.send_statistic.emit(statistic_dic)

                    # --- Save Logic ---
                    if self.save_fold:
                        os.makedirs(self.save_fold, exist_ok=True)
                        if self.vid_cap is None or not isinstance(dataset, (LoadImages, LoadWebcam)):  # Save images
                            save_path = os.path.join(self.save_fold,
                                                     time.strftime('%Y_%m_%d_%H_%M_%S',
                                                                   time.localtime()) + '.jpg')
                            cv2.imwrite(save_path, im0_processed)
                        else:  # Save video frame
                            if count == 1:  # Setup writer on first frame
                                # Use FPS from video if available, else default
                                save_fps = self.original_fps if self.original_fps > 0 else 25
                                # ... get width/height from im0_processed ...
                                width, height = im0_processed.shape[1], im0_processed.shape[0]
                                # ... setup self.out ...
                                self.out = cv2.VideoWriter(os.path.join(self.save_fold, time.strftime(
                                    '%Y_%m_%d_%H_%M_%S', time.localtime()) + '.mp4'), cv2.VideoWriter_fourcc(*"mp4v"), save_fps, (width, height))
                            if hasattr(self, 'out') and self.out:  # Check if writer exists
                                self.out.write(im0_processed)  # Write processed frame

                    # --- Playback Speed Control ---
                    if self.vid_cap and self.original_fps > 0 and self.play_speed > 0:
                        target_duration = (1.0 / self.original_fps) / self.play_speed
                        processing_time = time.time() - frame_start_time
                        sleep_duration = max(0, target_duration - processing_time)
                        time.sleep(sleep_duration)

                else:  # if not self.is_continue (paused)
                    time.sleep(0.1)  # Prevent busy-waiting when paused

            # --- Cleanup after loop exit ---
            print("Detection thread finished.")
            if self.vid_cap:
                self.vid_cap.release()
            if hasattr(self, 'out') and self.out:
                self.out.release()

        except Exception as e:
            self.send_msg.emit('%s' % e)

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


class MainWindow(QMainWindow, Ui_mainWindow):
    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        self.setupUi(self)
        self.m_flag = False

        # style 1: window can be stretched
        # self.setWindowFlags(Qt.CustomizeWindowHint | Qt.WindowStaysOnTopHint)
        # 设置工作目录为脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        os.chdir(script_dir)

        # 打印当前工作目录以确认
        print("Current working directory:", os.getcwd())

        # style 2: window can not be stretched
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint
                            | Qt.WindowSystemMenuHint | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint)
        # self.setWindowOpacity(0.85)  # Transparency of window

        self.minButton.clicked.connect(self.showMinimized)
        self.maxButton.clicked.connect(self.max_or_restore)
        # show Maximized window
        self.maxButton.animateClick(10)
        self.closeButton.clicked.connect(self.close)

        self.qtimer = QTimer(self)
        self.qtimer.setSingleShot(True)
        self.qtimer.timeout.connect(lambda: self.statistic_label.clear())

        # search models automatically
        self.comboBox.clear()
        self.pt_list = os.listdir('./pt')
        self.pt_list = [file for file in self.pt_list if file.endswith('.pt')]
        self.pt_list.sort(key=lambda x: os.path.getsize('./pt/'+x))
        self.comboBox.clear()
        self.comboBox.addItems(self.pt_list)
        self.qtimer_search = QTimer(self)
        self.qtimer_search.timeout.connect(lambda: self.search_pt())
        self.qtimer_search.start(2000)

        # yolov5 thread
        self.det_thread = DetThread()
        self.model_type = self.comboBox.currentText()
        self.det_thread.weights = "./pt/%s" % self.model_type
        self.det_thread.source = '0'
        self.det_thread.percent_length = self.progressBar.maximum()
        self.det_thread.send_raw.connect(
            lambda x: self.show_image(x, self.raw_video))
        self.det_thread.send_img.connect(
            lambda x: self.show_image(x, self.out_video))
        self.det_thread.send_statistic.connect(self.update_plot)
        self.det_thread.send_msg.connect(lambda x: self.show_msg(x))
        self.det_thread.send_percent.connect(
            lambda x: self.progressBar.setValue(x))
        self.det_thread.send_fps.connect(lambda x: self.fps_label.setText(x))

        self.fileButton.clicked.connect(self.open_file)

        self.runButton.clicked.connect(self.run_or_continue)
        self.stopButton.clicked.connect(self.stop)

        self.comboBox.currentTextChanged.connect(self.change_model)
        self.confSpinBox.valueChanged.connect(
            lambda x: self.change_val(x, 'confSpinBox'))
        self.confSlider.valueChanged.connect(
            lambda x: self.change_val(x, 'confSlider'))
        self.iouSpinBox.valueChanged.connect(
            lambda x: self.change_val(x, 'iouSpinBox'))
        self.iouSlider.valueChanged.connect(
            lambda x: self.change_val(x, 'iouSlider'))
        self.rateSpinBox.valueChanged.connect(
            lambda x: self.change_val(x, 'rateSpinBox'))
        self.rateSlider.valueChanged.connect(
            lambda x: self.change_val(x, 'rateSlider'))

        self.checkBox.clicked.connect(self.checkrate)
        self.saveCheckBox.clicked.connect(self.is_save)
        self.load_setting()

        # 初始化变量
        self.video_path = None
        self.video_writer = None
        self.frame_count = 0
        self.current_frame = 0
        self.fps = 0
        self.play_speed = 1.0
        self.is_playing = False
        
        # 连接信号和槽
        self.runButton.clicked.connect(self.toggle_play)
        self.stopButton.clicked.connect(self.stop_video)
        self.exportButton.clicked.connect(self.export_video)
        self.speedComboBox.currentTextChanged.connect(self.change_speed)
        self.progressBar.sliderPressed.connect(self.on_progress_pressed)
        self.progressBar.sliderReleased.connect(self.on_progress_released)

        # === Plot Initialization ===
        self.max_plot_points = 100 # Max data points to show on the plot
        self.plot_data = {} # Dictionary to store data for each class {class_name: deque}
        self.plot_curves = {} # Dictionary to store plot curve objects {class_name: PlotDataItem}
        self.plot_colors = {} # Dictionary to store colors for each class {class_name: color}
        self.time_points = deque(maxlen=self.max_plot_points) # Store time points (frame counts)
        self.current_plot_time = 0 # Track the current time point (frame count)

        # Setup PlotWidget
        self.chart_placeholder_1.setLabel('left', 'Count')
        self.chart_placeholder_1.setLabel('bottom', 'Frames')
        self.chart_placeholder_1.showGrid(x=True, y=True)
        self.chart_placeholder_1.addLegend()
        # Set text color for labels and legend
        label_style = {'color': '#ADD8E6', 'font-size': '12pt'}
        self.chart_placeholder_1.getAxis('left').setLabel('Count', **label_style)
        self.chart_placeholder_1.getAxis('bottom').setLabel('Frames', **label_style)
        self.chart_placeholder_1.getAxis('left').setTextPen(pg.mkPen(color='#ADD8E6'))
        self.chart_placeholder_1.getAxis('bottom').setTextPen(pg.mkPen(color='#ADD8E6'))
        # Access legend via plotItem
        legend = self.chart_placeholder_1.plotItem.legend
        if legend:
            legend.setLabelTextColor(pg.mkColor('#ADD8E6'))
        # === End Plot Initialization ===

    def search_pt(self):
        pt_list = os.listdir('./pt')
        pt_list = [file for file in pt_list if file.endswith('.pt')]
        pt_list.sort(key=lambda x: os.path.getsize('./pt/' + x))

        if pt_list != self.pt_list:
            self.pt_list = pt_list
            self.comboBox.clear()
            self.comboBox.addItems(self.pt_list)

    def is_save(self):
        """设置是否自动保存结果以及保存位置"""
        if self.saveCheckBox.isChecked():
            # 让用户选择保存路径
            save_path = QFileDialog.getExistingDirectory(self, "选择保存结果的文件夹", "./")
            if save_path:
                self.det_thread.save_fold = save_path
                self.statistic_msg(f'结果将保存到: {save_path}')
            else:
                self.det_thread.save_fold = './result'
                self.statistic_msg(f'结果将保存到默认路径: ./result')
        else:
            self.det_thread.save_fold = None
            self.statistic_msg('关闭自动保存')

    def checkrate(self):
        if self.checkBox.isChecked():
            self.det_thread.rate_check = True
        else:
            self.det_thread.rate_check = False

    def load_setting(self):
        config_file = 'config/setting.json'
        if not os.path.exists(config_file):
            iou = 0.26
            conf = 0.33
            rate = 10
            check = 0
            savecheck = 0
            new_config = {"iou": iou,
                          "conf": conf,
                          "rate": rate,
                          "check": check,
                          "savecheck": savecheck
                          }
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_json)
        else:
            config = json.load(open(config_file, 'r', encoding='utf-8'))
            if len(config) != 5:
                iou = 0.26
                conf = 0.33
                rate = 10
                check = 0
                savecheck = 0
            else:
                iou = config['iou']
                conf = config['conf']
                rate = config['rate']
                check = config['check']
                savecheck = config['savecheck']
        self.confSpinBox.setValue(conf)
        self.iouSpinBox.setValue(iou)
        self.rateSpinBox.setValue(rate)
        self.checkBox.setCheckState(check)
        self.det_thread.rate_check = check
        self.saveCheckBox.setCheckState(savecheck)
        self.is_save()

    def change_val(self, x, flag):
        if flag == 'confSpinBox':
            self.confSlider.setValue(int(x*100))
        elif flag == 'confSlider':
            self.confSpinBox.setValue(x/100)
            self.det_thread.conf_thres = x/100
        elif flag == 'iouSpinBox':
            self.iouSlider.setValue(int(x*100))
        elif flag == 'iouSlider':
            self.iouSpinBox.setValue(x/100)
            self.det_thread.iou_thres = x/100
        elif flag == 'rateSpinBox':
            self.rateSlider.setValue(x)
        elif flag == 'rateSlider':
            self.rateSpinBox.setValue(x)
            self.det_thread.rate = x * 10
        else:
            pass

    def statistic_msg(self, msg):
        self.statistic_label.setText(msg)
        # self.qtimer.start(3000)

    # 显示信息
    def show_msg(self, msg):
        self.runButton.setChecked(Qt.Unchecked)
        self.statistic_msg(msg)
        if msg == "Finished":
            self.saveCheckBox.setEnabled(True)

    def change_model(self, x):
        self.model_type = self.comboBox.currentText()
        self.det_thread.weights = "./pt/%s" % self.model_type
        self.statistic_msg('Change model to %s' % x)

    def open_file(self):
        config_file = 'config/fold.json'
        config = json.load(open(config_file, 'r', encoding='utf-8'))
        open_fold = config['open_fold']
        if not os.path.exists(open_fold):
            open_fold = os.getcwd()
        name, _ = QFileDialog.getOpenFileName(self, 'Video/image', open_fold, "Pic File(*.mp4 *.mkv *.avi *.flv "
                                              "*.jpg *.png)")
        if name:
            # 先停止当前视频
            self.stop()
            
            # 重置之前的视频数据
            if hasattr(self.det_thread, 'vid_cap') and self.det_thread.vid_cap:
                self.det_thread.vid_cap.release()
            
            if hasattr(self.det_thread, 'out') and self.det_thread.out:
                self.det_thread.out.release()
            
            # 清空显示
            self.raw_video.clear()
            self.out_video.clear()
            self.resultWidget.clear()
            
            # 更新视频路径
            self.video_path = name
            self.det_thread.source = name
            
            # 获取视频信息（用于进度条）
            if name.endswith(('.mp4', '.mkv', '.avi', '.flv')):
                cap = cv2.VideoCapture(name)
                self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
            
            self.reset_plot() # Reset the plot when opening a new file
            self.statistic_msg('Loaded file：{}'.format(os.path.basename(name)))
            config['open_fold'] = os.path.dirname(name)
            config_json = json.dumps(config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(config_json)
            
            # 自动开始运行
            self.runButton.setChecked(True)
            self.run_or_continue()

    # 窗口最大化
    def max_or_restore(self):
        if self.maxButton.isChecked():
            self.showMaximized()
        else:
            self.showNormal()

    def run_or_continue(self):
        self.det_thread.jump_out = False
        if self.runButton.isChecked():
            self.saveCheckBox.setEnabled(False)
            self.det_thread.is_continue = True
            if not self.det_thread.isRunning():
                self.det_thread.start()
            source = os.path.basename(self.det_thread.source)
            source = 'camera' if source.isnumeric() else source
            self.statistic_msg('Detecting >> model：{}，file：{}'.
                               format(os.path.basename(self.det_thread.weights),
                                      source))
        else:
            self.det_thread.is_continue = False
            self.statistic_msg('Pause')

    def stop(self):
        self.det_thread.jump_out = True
        self.saveCheckBox.setEnabled(True)

    # 鼠标按下
    def mousePressEvent(self, event):
        self.m_Position = event.pos()
        if event.button() == Qt.LeftButton:
            if 0 < self.m_Position.x() < self.groupBox.pos().x() + self.groupBox.width() and \
                    0 < self.m_Position.y() < self.groupBox.pos().y() + self.groupBox.height():
                self.m_flag = True

    # 鼠标按下移动控件
    def mouseMoveEvent(self, QMouseEvent):
        if Qt.LeftButton and self.m_flag:
            self.move(QMouseEvent.globalPos() - self.m_Position)

    def mouseReleaseEvent(self, QMouseEvent):
        self.m_flag = False

    @staticmethod
    def show_image(img_src, label):
        try:
            ih, iw, _ = img_src.shape
            w = label.geometry().width()
            h = label.geometry().height()
            # keep original aspect ratio
            if iw/w > ih/h:
                scal = w / iw
                nw = w
                nh = int(scal * ih)
                img_src_ = cv2.resize(img_src, (nw, nh))

            else:
                scal = h / ih
                nw = int(scal * iw)
                nh = h
                img_src_ = cv2.resize(img_src, (nw, nh))

            frame = cv2.cvtColor(img_src_, cv2.COLOR_BGR2RGB)
            img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.shape[2] * frame.shape[1],
                         QImage.Format_RGB888)
            label.setPixmap(QPixmap.fromImage(img))

        except Exception as e:
            print(repr(e))

    def reset_plot(self):
        """Clears the plot and resets data structures."""
        print("Resetting plot...")
        self.current_plot_time = 0
        self.time_points.clear()
        self.plot_data = {}
        # Access legend via plotItem
        legend = self.chart_placeholder_1.plotItem.legend
        # Remove existing curves from plot and legend
        for class_name, curve in self.plot_curves.items():
            try:
                self.chart_placeholder_1.removeItem(curve)
                if legend:
                    legend.removeItem(curve.name()) # Remove by name
            except Exception as e:
                 print(f"Error removing curve for {class_name}: {e}")
        self.plot_curves = {}
        self.chart_placeholder_1.clear() # Ensure plot is fully cleared
        # Re-add legend after clearing IF it doesn't exist (clear might remove it)
        if not self.chart_placeholder_1.plotItem.legend:
             self.chart_placeholder_1.addLegend()
        # Set legend text color again
        legend = self.chart_placeholder_1.plotItem.legend # Get potentially new legend
        if legend:
            legend.setLabelTextColor(pg.mkColor('#ADD8E6'))
        print("Plot reset complete.")

    def get_plot_color(self, class_name):
        """Assigns a unique color to each class name."""
        if class_name not in self.plot_colors:
            # Generate a random bright color
            r = random.randint(100, 255)
            g = random.randint(100, 255)
            b = random.randint(100, 255)
            self.plot_colors[class_name] = (r, g, b)
        return self.plot_colors[class_name]

    def update_plot(self, statistic_dic):
        """Updates the plot with new statistics data."""
        try:
            self.current_plot_time += 1
            self.time_points.append(self.current_plot_time)

            # Keep track of classes detected in this frame
            detected_classes_in_frame = set(statistic_dic.keys())

            # Update data for existing and new classes
            for class_name, count in statistic_dic.items():
                if class_name not in self.plot_data:
                    # Initialize data and curve for new class
                    self.plot_data[class_name] = deque(maxlen=self.max_plot_points)
                    # Fill previous points with 0 for this new curve
                    for _ in range(len(self.time_points) - 1):
                         self.plot_data[class_name].append(0)

                    color = self.get_plot_color(class_name)
                    pen = pg.mkPen(color=color, width=2)
                    curve = self.chart_placeholder_1.plot(pen=pen, name=class_name)
                    self.plot_curves[class_name] = curve
                    print(f"Added plot curve for: {class_name}")

                # Append new count (or 0 if not detected this frame but existed before)
                self.plot_data[class_name].append(count)

            # For classes that existed but weren't detected this frame, append 0
            existing_classes = set(self.plot_data.keys())
            undetected_classes = existing_classes - detected_classes_in_frame
            for class_name in undetected_classes:
                 if len(self.plot_data[class_name]) < len(self.time_points): # Ensure alignment
                      self.plot_data[class_name].append(0)

            # Update plot curves
            valid_time_points = list(self.time_points)
            for class_name, curve in self.plot_curves.items():
                valid_data = list(self.plot_data[class_name])
                # Ensure data aligns with time points (might be shorter if class just appeared)
                current_len_diff = len(valid_time_points) - len(valid_data)
                if current_len_diff > 0:
                     aligned_data = [0] * current_len_diff + valid_data
                else:
                     aligned_data = valid_data
                # Ensure lengths match exactly before setting data
                if len(valid_time_points) == len(aligned_data):
                    curve.setData(x=valid_time_points, y=aligned_data)
                else:
                     print(f"Warning: Data length mismatch for {class_name}. Time: {len(valid_time_points)}, Data: {len(aligned_data)}")

        except Exception as e:
            print(f"Error updating plot: {e}")

    def closeEvent(self, event):
        self.det_thread.jump_out = True
        config_file = 'config/setting.json'
        config = dict()
        config['iou'] = self.iouSpinBox.value()
        config['conf'] = self.confSpinBox.value()
        config['rate'] = self.rateSpinBox.value()
        config['check'] = self.checkBox.checkState()
        config['savecheck'] = self.saveCheckBox.checkState()
        config_json = json.dumps(config, ensure_ascii=False, indent=2)
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(config_json)
        sys.exit(0)

    def toggle_play(self):
        if not self.video_path:
            return
            
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.det_thread.source = self.video_path
            self.det_thread.play_speed = self.play_speed
            self.det_thread.is_continue = True
            self.det_thread.start()
        else:
            self.det_thread.is_continue = False
            
    def stop_video(self):
        self.is_playing = False
        self.det_thread.is_continue = False
        self.current_frame = 0
        self.progressBar.setValue(0)
        
    def change_speed(self, speed_text):
        speed = float(speed_text.replace('x', ''))
        self.play_speed = speed
        if self.is_playing:
            self.det_thread.play_speed = speed
            
    def on_progress_pressed(self):
        self.det_thread.is_continue = False
        
    def on_progress_released(self):
        if not self.video_path:
            return

        # Get total frame count from DetThread if available
        total_frames = 0
        if self.det_thread and hasattr(self.det_thread, 'vid_cap') and self.det_thread.vid_cap:
            try:
                 total_frames = int(self.det_thread.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            except Exception as e:
                 print(f"Error getting total frames: {e}")
        elif hasattr(self, 'frame_count') and self.frame_count > 0:
             total_frames = self.frame_count # Fallback to value stored in MainWindow

        if total_frames <= 0:
            print("Cannot seek: Total frame count not available.")
            # Optionally resume play without seeking if it was paused
            # if self.is_playing and not self.det_thread.is_continue:
            #    self.det_thread.is_continue = True
            return

        value = self.progressBar.value()
        # Calculate target frame based on progress bar max value (which is percent_length)
        frame_pos = int(value * total_frames / self.det_thread.percent_length)

        print(f"Progress bar released. Value: {value}, TotalFrames: {total_frames}, TargetFrame: {frame_pos}")

        # Set the seek_frame attribute in the detection thread
        self.det_thread.seek_frame = frame_pos

        # If it was playing, ensure it continues after seeking
        # The thread will handle continuing after the seek operation completes
        if self.is_playing and not self.det_thread.is_continue:
             # We might want to set is_continue=True immediately,
             # but the thread handles this internally after seek now.
             print("Requesting seek and continuing play...")
             self.det_thread.is_continue = True # Tell thread to continue after seek

    def update_progress(self, value):
        self.progressBar.setValue(value)
        
    def update_fps(self, fps):
        self.fps = fps
        self.fps_label.setText(f"FPS: {fps:.1f}")
        
    def export_video(self):
        """导出处理后的视频到用户指定位置"""
        if not self.video_path:
            QMessageBox.warning(self, "警告", "请先导入视频文件!")
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出视频",
            os.path.join(os.getcwd(), "export_" + os.path.basename(self.video_path)),
            "Video Files (*.mp4 *.avi *.mkv)"
        )
        
        if file_path:
            try:
                # 获取原始视频的帧率和分辨率
                cap = cv2.VideoCapture(self.video_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                # 创建进度消息框
                progress_dlg = QMessageBox(self)
                progress_dlg.setWindowTitle("导出进度")
                progress_dlg.setText("正在导出视频，请稍候...")
                progress_dlg.setStandardButtons(QMessageBox.Cancel)
                progress_dlg.setModal(False)
                progress_dlg.show()
                
                # 创建视频写入器
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(file_path, fourcc, fps, (width, height))
                
                # 重新处理视频并保存
                processed_frames = 0
                QApplication.processEvents()  # 更新UI
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                        
                    # 处理帧
                    processed_frame = self.det_thread.process_frame(frame)
                    out.write(processed_frame)
                    
                    # 更新进度
                    processed_frames += 1
                    if processed_frames % 10 == 0:  # 每10帧更新一次进度
                        progress_percent = int(processed_frames / frame_count * 100)
                        progress_dlg.setText(f"正在导出视频: {progress_percent}% ({processed_frames}/{frame_count})")
                        QApplication.processEvents()  # 更新UI
                        
                        # 检查是否取消
                        if progress_dlg.clickedButton() == progress_dlg.button(QMessageBox.Cancel):
                            break
                
                cap.release()
                out.release()
                progress_dlg.close()
                
                # 完成消息
                if processed_frames >= frame_count - 10:  # 容许几帧的误差
                    QMessageBox.information(self, "提示", f"视频导出完成!\n保存路径: {file_path}")
                else:
                    QMessageBox.warning(self, "警告", f"导出被取消，已完成 {processed_frames}/{frame_count} 帧")
                    
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出视频时发生错误: {str(e)}")
                print(f"导出错误: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    myWin = MainWindow()
    # 设置窗口大小为中等大小
    myWin.resize(1200, 800)
    myWin.show()
    sys.exit(app.exec_())

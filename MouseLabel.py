# 这段代码定义了两个自定义的 QLabel 类，用于处理鼠标事件：

from PyQt5.QtWidgets import QLabel
from PyQt5.QtCore import Qt, pyqtSignal


class LabelMouse(QLabel):
    double_clicked = pyqtSignal()

    # 鼠标双击事件
    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()

    def mouseMoveEvent(self):
        """
        当鼠标划过标签label2时触发事件
        :return:
        """
        print('当鼠标划过标签label2时触发事件')


class Label_click_Mouse(QLabel):
    clicked = pyqtSignal()  # 自定义信号
    right_clicked = pyqtSignal()  # 自定义信号

    def __init__(self, parent=None):
        super(Label_click_Mouse, self).__init__(parent)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        elif event.button() == Qt.RightButton:
            self.right_clicked.emit()
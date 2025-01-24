'''
这段代码使用PyQt5创建了一个简单的GUI应用程序，并加载了一个RTSP对话框界面。具体功能如下：

1.导入模块：导入必要的PyQt5模块和自定义的UI文件。
2.定义窗口类：Window类继承自QWidget和Ui_Form，并在初始化时调用setupUi方法设置界面。
3.主程序入口：创建QApplication实例，实例化Window对象并显示窗口，最后进入应用程序主循环。
'''
import sys
from PyQt5.QtWidgets import QApplication, QWidget
from dialog.rtsp_dialog import Ui_Form


class Window(QWidget, Ui_Form):
    def __init__(self):
        super(Window, self).__init__()
        self.setupUi(self)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec_())

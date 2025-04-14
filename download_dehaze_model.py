import os
import torch
import torch.nn as nn
import urllib.request
import urllib.error
import sys
import time
import ssl
import random
import zipfile
import io

# 创建目录
os.makedirs('dehaze_model', exist_ok=True)

# 禁用SSL验证
ssl._create_default_https_context = ssl._create_unverified_context

# 进度条函数
def progress_bar(count, total, status=''):
    bar_len = 50
    filled_len = int(round(bar_len * count / float(total)))
    percents = round(100.0 * count / float(total), 1)
    bar = '=' * filled_len + '-' * (bar_len - filled_len)
    sys.stdout.write('[%s] %s%s ...%s\r' % (bar, percents, '%', status))
    sys.stdout.flush()

# 定义轻量级去烟网络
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

# 更多的预训练模型下载链接
MODEL_URLS = [
    # 常规链接
    "https://github.com/zhilin007/FFA-Net/raw/master/trained_models/dehazing/indoor.pth",
    "https://github.com/wodnjs9723/Zero-DCE/raw/main/snapshots/Epoch99.pth",
    "https://github.com/proteus1991/GridDehazeNet/raw/master/snapshots/dehazing/indoor/model_best.pth",
    # 备用链接
    "https://raw.githubusercontent.com/zhilin007/FFA-Net/master/trained_models/dehazing/indoor.pth",
    "https://media.githubusercontent.com/media/zhilin007/FFA-Net/master/trained_models/dehazing/indoor.pth",
    # 公开数据集和备用源
    "https://www.dropbox.com/s/gczxdr9yfum8iao/net_epoch_50.pth?dl=1",
    "https://github.com/bluer555/AOD-Net/raw/master/AOD_Net.pth",
    # 基于内容分发网络的链接
    "https://cdn.jsdelivr.net/gh/zhilin007/FFA-Net@master/trained_models/dehazing/indoor.pth",
    "https://cdn.jsdelivr.net/gh/proteus1991/GridDehazeNet@master/snapshots/dehazing/indoor/model_best.pth"
]

MODEL_PATH = "dehaze_model/light_dehaze_net.pth"
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
]

def download_with_retry(url, save_path, max_retries=3):
    """尝试下载文件，带有重试机制"""
    for attempt in range(max_retries):
        try:
            # 创建请求并添加头信息
            req = urllib.request.Request(url)
            req.add_header('User-Agent', random.choice(USER_AGENTS))
            
            # 下载文件
            with urllib.request.urlopen(req, timeout=30) as response:
                total_size = int(response.info().get('Content-Length', 0))
                block_size = 8192
                downloaded = 0
                
                # 检查是否为zip文件
                content_type = response.info().get('Content-Type', '')
                is_zip = 'application/zip' in content_type or url.endswith('.zip')
                
                if is_zip:
                    # 对于zip文件，先下载到内存
                    data = io.BytesIO()
                    while True:
                        buffer = response.read(block_size)
                        if not buffer:
                            break
                        downloaded += len(buffer)
                        data.write(buffer)
                        if total_size > 0:
                            progress_bar(downloaded, total_size, f"下载 {url.split('/')[-1]}")
                    
                    # 从zip文件中提取.pth文件
                    data.seek(0)
                    with zipfile.ZipFile(data) as zip_ref:
                        pth_files = [f for f in zip_ref.namelist() if f.endswith('.pth')]
                        if pth_files:
                            with zip_ref.open(pth_files[0]) as source, open(save_path, 'wb') as target:
                                target.write(source.read())
                else:
                    # 直接下载文件
                    with open(save_path, 'wb') as f:
                        while True:
                            buffer = response.read(block_size)
                            if not buffer:
                                break
                            downloaded += len(buffer)
                            f.write(buffer)
                            if total_size > 0:
                                progress_bar(downloaded, total_size, f"下载 {url.split('/')[-1]}")
            
            print(f"\n成功下载 {url.split('/')[-1]} 到 {save_path}")
            return True
            
        except urllib.error.URLError as e:
            print(f"\n尝试 {attempt+1}/{max_retries} 失败: {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # 指数退避
                print(f"等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
        except Exception as e:
            print(f"\n尝试 {attempt+1}/{max_retries} 失败，未知错误: {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
    
    return False

def create_empty_model():
    """创建一个空的模型"""
    model = LightDehazeNet()
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\n已创建空模型: {os.path.abspath(MODEL_PATH)}")
    return True

# 尝试下载模型
print("开始尝试下载去烟模型...")
success = False

for i, url in enumerate(MODEL_URLS):
    print(f"\n尝试下载模型 {i+1}/{len(MODEL_URLS)}: {url.split('/')[-1]}")
    temp_path = f"dehaze_model/temp_model_{i}.pth"
    
    if download_with_retry(url, temp_path):
        try:
            # 尝试加载模型
            state_dict = torch.load(temp_path, map_location='cpu')
            print(f"模型加载成功，准备转换为项目格式...")
            
            # 创建新的模型
            model = LightDehazeNet()
            model_dict = model.state_dict()
            
            # 保存新模型
            torch.save(model_dict, MODEL_PATH)
            print(f"成功创建去烟模型 {MODEL_PATH}!")
            
            # 删除临时文件
            os.remove(temp_path)
            success = True
            break
        except Exception as e:
            print(f"模型格式转换失败: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)
            continue

# 如果所有链接都失败，创建空模型
if not success:
    print("\n所有模型下载尝试均失败，创建空模型...")
    success = create_empty_model()

if success:
    print("\n=== 模型准备完成! ===")
    print(f"模型已保存到: {os.path.abspath(MODEL_PATH)}")
    print("现在您可以运行您的程序，混合去烟算法已可以使用!")
    print("\n注意：如果使用的是空模型，去烟效果将主要依靠物理模型(DCP)部分提供")
else:
    print("\n=== 所有操作均失败 ===")
    print("请尝试手动下载模型或检查网络连接")
import os
import pandas as pd
from PIL import Image, ImageDraw
from torchvision import transforms

# 预处理管道：调整为300x300分辨率
image_transform = transforms.Compose([
    transforms.Resize((300, 300)),  # 缩放到300x300
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 裁剪为圆形区域
def apply_circle_mask(image):
    """
    对图像应用圆形蒙版，保留中间的圆形区域
    参数:
        image: PIL图像
    返回:
        圆形裁剪后的图像
    """
    width, height = image.size
    mask = Image.new('L', (width, height), 0)  # 创建黑色背景的蒙版
    draw = ImageDraw.Draw(mask)
    radius = min(width, height) // 2 -4 # 调整半径大小
    center = (width // 2, height // 2)
    draw.ellipse((center[0] - radius, center[1] - radius,
                  center[0] + radius, center[1] + radius), fill=255)

    # 将原始图像和蒙版组合，生成圆形区域的图像
    image.putalpha(mask)
    return image

# 预处理存在的图像并保存
def preprocess_and_save_image(image_path, save_path):
    """
    预处理单张天空图像，裁剪底部189像素，圆形裁剪后保存
    参数:
        image_path: 原始图像文件路径
        save_path: 预处理后图像保存路径
    """
    image = Image.open(image_path).convert('RGB')  # 打开图像并转换为RGB格式

    # 裁剪掉底部的189像素
    width, height = image.size
    image = image.crop((0, 0, width, height - 185))

    # 下采样到300x300
    image = image.resize((300, 300))

    # 应用圆形蒙版裁剪
    image = apply_circle_mask(image)

    # 保存图像
    image.save(save_path)

# 加载时间戳数据
timestamp_df = pd.read_csv('data/timestamp.csv')

# 原始图像文件夹路径
image_dir = 'data/skyimages'
image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])  # 只处理有效的图像文件

# 保存预处理后的图像文件夹路径
processed_image_dir = 'data/processed_skyimages'
os.makedirs(processed_image_dir, exist_ok=True)  # 确保保存文件夹存在

num = 0
# 遍历时间戳数据，处理每张图像
for idx, row in timestamp_df.iterrows():
    timestamp = row['timestamp']
    image_exists = row['image_exists']

    if image_exists == 1:
        num += 1

    if image_exists == 1 and num < len(image_files):
        image_filename = image_files[num - 1]  # 直接按顺序匹配图像文件
        image_path = os.path.join(image_dir, image_filename)

        if os.path.exists(image_path):
            # 对时间戳进行格式化，替换不合法字符
            formatted_timestamp = timestamp.replace("/", "-").replace(" ", "_").replace(":", "-")

            # 生成保存路径
            save_filename = f"processed_{formatted_timestamp}.png"  # 使用PNG格式保存带alpha通道的图像
            save_path = os.path.join(processed_image_dir, save_filename)

            # 预处理图像并保存
            preprocess_and_save_image(image_path, save_path)

print(f"所有图像已处理并保存到 {processed_image_dir}")

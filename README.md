变压器漏油故障诊断![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/64ce2dba514841aeadd8b8d7c8b97a7a.png)

YOLO数据集格式 txt格式
训练集train338张 验证集val27张
目标检测
可明确检测到每一处漏油![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f29a21acb72e4d9b8ead7131e774bd9c.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/05b81dffd5374876ad0686e40882734f.png)
如何使用YOLOv8进行变压器漏油故障诊断的训练。我们将使用Python和YOLOv8的官方库来完成这个任务。

### 1. 数据集准备

确保你的数据集按照以下结构组织：

```
transformer_leak_detection/
│
├── images/
│   ├── train/
│   ├── val/
│
├── labels/
│   ├── train/
│   ├── val/
│
└── data.yaml
```

### 2. 数据集标注

确保你的数据集已经标注，并且标注文件是YOLO格式的txt文件。每个标注文件包含以下格式：

```
class_id x_center y_center width height
```

例如，一个标注文件可能如下所示：

```
0 0.5 0.5 0.2 0.2
```

### 3. 数据配置文件 (`data.yaml`)

创建一个`data.yaml`文件，用于配置数据集：

```yaml
train: ./transformer_leak_detection/images/train
val: ./transformer_leak_detection/images/val
test: ./transformer_leak_detection/images/test

nc: 1  # 类别数量（1类）
names: ['leak']  # 类别名称
```

### 4. 安装YOLOv8

确保你已经安装了YOLOv8。你可以使用以下命令安装：

```bash
pip install ultralytics
```

### 5. 训练模型

使用以下命令训练模型：

```bash
python train.py --data ./transformer_leak_detection/data.yaml --img 640 --batch 16 --epochs 100 --name yolov8_custom_leak_detection --weights yolov8n.pt
```

### 6. 评估模型

评估训练好的模型：

```bash
python val.py --data ./transformer_leak_detection/data.yaml --weights runs/train/yolov8_custom_leak_detection/weights/best.pt
```

### 7. 示例代码

#### 7.1. 数据预处理示例

```python
import os
import shutil

def prepare_data(input_dir, output_dir, split='train'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            label_path = os.path.join(input_dir, filename.replace('.jpg', '.txt'))
            if os.path.exists(label_path):
                shutil.copy(img_path, os.path.join(output_dir, 'images', split))
                shutil.copy(label_path, os.path.join(output_dir, 'labels', split))

# 示例用法
prepare_data('./raw_data/train', './transformer_leak_detection', split='train')
prepare_data('./raw_data/val', './transformer_leak_detection', split='val')
```

#### 7.2. 训练模型示例

```python
import torch
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 配置数据集
data_yaml_path = './transformer_leak_detection/data.yaml'

# 训练模型
model.train(data=data_yaml_path, epochs=100, imgsz=640, batch=16, name='yolov8_custom_leak_detection')
```

#### 7.3. 评估模型示例

```python
# 加载训练好的模型
model = YOLO('runs/train/yolov8_custom_leak_detection/weights/best.pt')

# 评估模型
results = model.val(data=data_yaml_path)

# 打印评估结果
print(results.metrics)
```

### 8. 运行和调试

确保你的环境配置正确，并且所有依赖项都已安装。运行模型训练和评估时，确保模型文件路径正确，并且数据集路径正确。


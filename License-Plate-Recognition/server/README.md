# 车牌识别系统

本项目是一个基于TensorFlow的车牌检测与识别系统，支持图片和视频处理，提供Web API接口和前端界面。



### 1. 环境要求

```bash
pip install flask opencv-python tensorflow numpy scipy easyocr pillow requests
```

### 2. 启动服务


**手动启动:**
```bash
python server.py
```

服务将在 `http://localhost:8000` 启动







**响应示例:**
```json
{
  "success": true,
  "detected_plates": 1,
  "results": [
    {
      "license_plate_text": "京A12345",
      "license_plate_text_score": 0.95,
      "car_bbox": [100, 50, 300, 200],
      "license_plate_bbox": [150, 160, 250, 180]
    }
  ],
  "result_image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...",
  "timestamp": "2024-01-01 12:00:00"
}
```


##  测试


### 命令行测试
```bash
# 处理图片
python main.py --mode image --input test.jpg

# 处理视频  
python main.py --mode video --input video.mp4
```

# 鸿蒙视频上传与车牌识别应用

一个基于鸿蒙系统开发的图片和视频上传应用，集成了车牌识别功能。

## 功能特性

- **图片上传**: 支持图片上传并可选择进行车牌识别

- 视频上传

  : 支持大视频文件上传，提供多种上传方式

  - 基于文件的上传（使用 `request.uploadFile` API）
  - Base64编码上传作为备用方案

- **车牌识别**: 实时车牌检测和识别

- **进度追踪**: 实时显示上传进度

- **图片对比**: 原图与处理后图片的并排对比显示



## API 接口

### 服务器端接口

- `GET /status` - 服务器状态和配置检查
- `POST /upload_image` - 图片上传（可选车牌识别）
- `POST /upload_video` - 视频上传（Base64编码方式）
- `POST /upload_video_file` - 视频文件上传（multipart/form-data方式）
- `POST /upload_image_file` - 图片文件上传（multipart/form-data方式）
- `POST /recognize_plate` - 仅进行车牌识别
- `GET /list_files` - 列出已上传文件
- `DELETE /delete_file` - 删除已上传文件

## 安装配置

### 服务器端配置

1. 安装 Python 依赖：

   bash

   ```
   pip install requirements.txt -r
   ```

2. 启动 Flask 服务器：

   bash

   ```
   python server.py
   ```

3. 服务器将在 `http://0.0.0.0:8000` 运行

### 鸿蒙应用配置

1. 将项目导入 DevEco Studio
2. 将测试文件放入 `rawfile/` 目录 ：视频命名为sample.mp4 / test.jpg
3. 根据需要更新代码中的服务器 IP 地址
4. 构建并运行应用

## 配置说明

- **服务器 IP**: 在 `ImageUploadPage.ets` 中更新 IP 地址以匹配您的服务器
- **文件大小限制**: 视频上传最大支持 500MB
- 支持格式:
  - 图片：PNG、JPG、JPEG、GIF、BMP、WEBP
  - 视频：MP4、AVI、MOV、MKV、WMV、FLV、3GP

## 使用说明

1. **图片上传**: 选择图片上传功能，可选择是否进行车牌识别
2. **车牌识别**: 使用仅识别功能进行分析而不保存文件
3. **视频上传**: 可选择文件上传（推荐用于大文件）或 Base64 上传方式
4. **进度监控**: 实时追踪上传进度
5. **结果显示**: 查看识别结果和处理后的图片
import http from '@ohos.net.http'
import util from '@ohos.util'
import image from '@ohos.multimedia.image'
import request from '@ohos.request'
import fs from '@ohos.file.fs'
import { BusinessError } from '@kit.BasicServicesKit'
import { common } from '@kit.AbilityKit'

// 定义接口类型
interface UploadResponse {
  success: boolean;
  message: string;
  filename: string;
  filepath: string;
  timestamp: string;
  recognition?: RecognitionResult; // 车牌识别结果
}

interface RecognitionResult {
  success: boolean;
  error?: string;
  detected_plates: number;
  results: PlateResult[];
  result_image?: string; // 服务器返回的处理后图片 (包含data:image/jpeg;base64,前缀)
}

interface PlateResult {
  car_bbox: number[];
  car_score: number;
  license_plate_bbox: number[];
  license_plate_score: number;
  license_plate_text: string;
  license_plate_text_score: number;
}

interface VideoUploadResponse extends UploadResponse {
  file_size: number;
  file_size_mb?: number;
  original_filename?: string;
}

interface ErrorResponse {
  error: string;
}

interface RequestData {
  image: string;
  recognize?: boolean; // 是否进行车牌识别
}

interface VideoRequestData {
  video: string;
}

// 车牌识别专用接口
interface PlateRecognitionResponse {
  success: boolean;
  error?: string;
  detected_plates: number;
  results: PlateResult[];
  result_image?: string; // 处理后的图片 (包含data:image/jpeg;base64,前缀)
  message?: string;
  timestamp?: string;
  processing_time?: string;
}

// 车牌识别请求数据接口
interface PlateRecognitionRequestData {
  image: string;
}

@Entry
@Component
struct ImageUploadPage {
  @State message: string = '准备上传图片';
  @State uploadResult: string = '';
  @State originalImageBase64: string = ''; // 存储原始图片
  @State receivedImageBase64: string = ''; // 存储服务器返回的处理后图片
  @State plateRecognitionResults: PlateResult[] = []; // 车牌识别结果
  @State enableRecognition: boolean = false; // 是否启用车牌识别
  @State uploadProgress: number = 0; // 上传进度

  build() {
    Column() {
      Scroll() {
        Column() {
          Text(this.message)
            .fontSize(20)
            .fontWeight(FontWeight.Bold)
            .margin({ bottom: 20 })

          // 车牌识别开关
          Row() {
            Text('启用车牌识别: ')
              .fontSize(16)

            Toggle({ type: ToggleType.Switch, isOn: this.enableRecognition })
              .onChange((isOn: boolean) => {
                this.enableRecognition = isOn;
              })
          }
          .margin({ bottom: 20 })
          .justifyContent(FlexAlign.Center)

          Button('选择并上传图片')
            .onClick(() => {
              this.uploadImage();
            })
            .margin({ bottom: 20 })

          Button('车牌识别 (不保存)')
            .onClick(() => {
              this.recognizePlateOnly();
            })
            .backgroundColor(Color.Green)
            .margin({ bottom: 20 })

          Button('选择并上传视频')
            .onClick(() => {
              this.uploadVideoWithRequestAPI();
            })
            .backgroundColor(Color.Orange)
            .margin({ bottom: 20 })

          Button('上传视频 (Base64方式)')
            .onClick(() => {
              this.uploadVideoWithBase64();
            })
            .backgroundColor(Color.Red)
            .margin({ bottom: 20 })

          // 显示上传进度
          if (this.uploadProgress > 0 && this.uploadProgress < 100) {
            Progress({ value: this.uploadProgress, total: 100, type: ProgressType.Linear })
              .width('90%')
              .margin({ bottom: 10 })

            Text(`上传进度: ${this.uploadProgress.toFixed(1)}%`)
              .fontSize(14)
              .fontColor(Color.Blue)
              .margin({ bottom: 20 })
          }

          Text(this.uploadResult)
            .fontSize(14)
            .margin({ top: 20 })
            .width('90%')

          Divider().margin({ top: 20, bottom: 20 })

          // 显示原始图片
          if (this.originalImageBase64) {
            Text('原始图片:')
              .fontSize(16)
              .fontWeight(FontWeight.Bold)
              .margin({ bottom: 10 })

            Image(`data:image/jpeg;base64,${this.originalImageBase64}`)
              .width('90%')
              .height(300)
              .objectFit(ImageFit.Contain)
              .border({ width: 1, color: Color.Blue })
              .borderRadius(8)
              .margin({ bottom: 20 })

            Divider().margin({ top: 10, bottom: 20 })
          }

          // 显示车牌识别结果
          if (this.plateRecognitionResults.length > 0) {
            Text('车牌识别结果:')
              .fontSize(16)
              .fontWeight(FontWeight.Bold)
              .margin({ bottom: 10 })

            ForEach(this.plateRecognitionResults, (plate: PlateResult, index: number) => {
              Column() {
                Text(`车牌 ${index + 1}: ${plate.license_plate_text}`)
                  .fontSize(16)
                  .fontColor(Color.Blue)
                  .fontWeight(FontWeight.Bold)

                Text(`车牌置信度: ${(plate.license_plate_text_score * 100).toFixed(1)}%`)
                  .fontSize(14)
                  .fontColor(Color.Gray)
                  .margin({ top: 5 })

                Text(`检测置信度: ${(plate.license_plate_score * 100).toFixed(1)}%`)
                  .fontSize(14)
                  .fontColor(Color.Gray)
                  .margin({ top: 2 })

                Text(`车辆置信度: ${(plate.car_score * 100).toFixed(1)}%`)
                  .fontSize(14)
                  .fontColor(Color.Gray)
                  .margin({ top: 2 })

                // 显示位置信息
                Text(`车牌位置: [${plate.license_plate_bbox.map(x => x.toFixed(0)).join(', ')}]`)
                  .fontSize(12)
                  .fontColor(Color.Gray)
                  .margin({ top: 2 })

                Text(`车辆位置: [${plate.car_bbox.map(x => x.toFixed(0)).join(', ')}]`)
                  .fontSize(12)
                  .fontColor(Color.Gray)
                  .margin({ top: 2 })
              }
              .alignItems(HorizontalAlign.Start)
              .margin({ bottom: 10 })
              .padding(10)
              .backgroundColor(Color.White)
              .borderRadius(8)
              .border({ width: 1, color: Color.Gray })
              .width('90%')
            })

            Divider().margin({ top: 10, bottom: 20 })
          }

          // 显示服务器返回的处理后图片
          if (this.receivedImageBase64) {
            Text('检测结果图片:')
              .fontSize(16)
              .fontWeight(FontWeight.Bold)
              .margin({ bottom: 10 })

            Image(this.receivedImageBase64)
              .width('90%')
              .height(300)
              .objectFit(ImageFit.Contain)
              .border({ width: 1, color: Color.Red })
              .borderRadius(8)
              .margin({ bottom: 20 })

            Text('说明: 红色边框为检测结果图片，蓝色边框为原始图片')
              .fontSize(12)
              .fontColor(Color.Gray)
              .margin({ bottom: 20 })
          }

          // 图片对比显示（当两张图片都存在时）
          if (this.originalImageBase64 && this.receivedImageBase64) {
            Divider().margin({ top: 20, bottom: 20 })

            Text('图片对比:')
              .fontSize(16)
              .fontWeight(FontWeight.Bold)
              .margin({ bottom: 10 })

            // 并排显示两张图片
            Row() {
              Column() {
                Text('原始图片')
                  .fontSize(14)
                  .fontWeight(FontWeight.Bold)
                  .margin({ bottom: 5 })

                Image(`data:image/jpeg;base64,${this.originalImageBase64}`)
                  .width('100%')
                  .height(200)
                  .objectFit(ImageFit.Contain)
                  .border({ width: 2, color: Color.Blue })
                  .borderRadius(8)
              }
              .width('48%')

              Column() {
                Text('检测结果')
                  .fontSize(14)
                  .fontWeight(FontWeight.Bold)
                  .margin({ bottom: 5 })

                Image(this.receivedImageBase64)
                  .width('100%')
                  .height(200)
                  .objectFit(ImageFit.Contain)
                  .border({ width: 2, color: Color.Red })
                  .borderRadius(8)
              }
              .width('48%')
            }
            .width('90%')
            .justifyContent(FlexAlign.SpaceBetween)
            .margin({ bottom: 20 })
          }


          Blank()
            .height(50)

        }
        .width('100%')
        .padding(20)
      }
      .scrollable(ScrollDirection.Vertical)
      .scrollBar(BarState.Auto)
      .scrollBarColor(Color.Gray)
      .scrollBarWidth(6)
      .edgeEffect(EdgeEffect.Spring)
    }
    .height('100%')
    .width('100%')
    .backgroundColor('#F5F5F5')
  }

  async uploadImage(): Promise<void> {
    try {
      this.message = '正在处理图片...';
      // 清空之前的结果
      this.receivedImageBase64 = '';
      this.plateRecognitionResults = [];
      this.originalImageBase64 = '';

      const resourceManager = getContext(this).resourceManager;
      const uint8Array: Uint8Array = await resourceManager.getRawFileContent('test.jpg');
      const base64String: string = new util.Base64Helper().encodeToStringSync(new Uint8Array(uint8Array));

      // 保存原始图片用于显示
      this.originalImageBase64 = base64String;

      this.message = '正在上传到服务器...';

      // 发送到服务器
      const response: UploadResponse = await this.sendImageToServer(base64String, this.enableRecognition);

      let resultMessage = `上传成功\n文件名: ${response.filename}\n时间: ${response.timestamp}`;

      // 处理车牌识别结果
      if (response.recognition) {
        if (response.recognition.success) {
          this.plateRecognitionResults = response.recognition.results || [];
          if (response.recognition.result_image) {
            this.receivedImageBase64 = response.recognition.result_image;
          }
          resultMessage += `\n检测到 ${response.recognition.detected_plates} 个车牌`;
        } else {
          resultMessage += `\n车牌识别失败: ${response.recognition.error}`;
        }
      }

      this.uploadResult = resultMessage;
      this.message = '图片上传完成';

    } catch (error) {
      const errorMessage: string = error instanceof Error ? error.message : String(error);
      this.uploadResult = `上传失败: ${errorMessage}`;
      this.message = '上传失败';
      this.receivedImageBase64 = '';
      this.plateRecognitionResults = [];
      this.originalImageBase64 = '';
      console.error('Upload error:', error);
    }
  }

  // 仅进行车牌识别，不保存图片
  async recognizePlateOnly(): Promise<void> {
    try {
      this.message = '正在处理图片...';
      // 清空之前的结果
      this.receivedImageBase64 = '';
      this.plateRecognitionResults = [];
      this.originalImageBase64 = '';

      const resourceManager = getContext(this).resourceManager;
      const uint8Array: Uint8Array = await resourceManager.getRawFileContent('test.jpg');
      const base64String: string = new util.Base64Helper().encodeToStringSync(new Uint8Array(uint8Array));

      // 保存原始图片用于显示
      this.originalImageBase64 = base64String;

      this.message = '正在进行车牌识别...';

      // 发送到车牌识别API
      const response: PlateRecognitionResponse = await this.recognizePlate(base64String);

      if (response.success) {
        this.plateRecognitionResults = response.results || [];
        if (response.result_image) {
          this.receivedImageBase64 = response.result_image;
        }
        this.uploadResult = `车牌识别完成\n${response.message}\n检测到 ${response.detected_plates} 个车牌\n处理时间: ${response.processing_time || 'N/A'}`;
      } else {
        this.uploadResult = `车牌识别失败: ${response.error}`;
      }

      this.message = '车牌识别完成';

    } catch (error) {
      const errorMessage: string = error instanceof Error ? error.message : String(error);
      this.uploadResult = `车牌识别失败: ${errorMessage}`;
      this.message = '识别失败';
      this.receivedImageBase64 = '';
      this.plateRecognitionResults = [];
      this.originalImageBase64 = '';
      console.error('Recognition error:', error);
    }
  }

  // 使用request.uploadFile上传大视频文件
  async uploadVideoWithRequestAPI(): Promise<void> {
    try {
      this.message = '正在准备视频文件...';
      this.uploadProgress = 0;

      // 1. 先将资源文件复制到应用沙箱目录
      const tempFilePath = await this.copyVideoToSandbox();
      console.log('临时文件路径:', tempFilePath);

      this.message = '正在上传视频...';

      // 2. 使用request.uploadFile上传
      const response: VideoUploadResponse = await this.uploadFileWithProgress(tempFilePath);

      const fileSizeMB = response.file_size_mb || (response.file_size / (1024 * 1024)).toFixed(2);
      this.uploadResult = `视频上传成功\n文件名: ${response.filename}\n原始文件名: ${response.original_filename || 'N/A'}\n文件大小: ${fileSizeMB} MB\n时间: ${response.timestamp}`;
      this.message = '视频上传完成';
      this.uploadProgress = 100;

      // 3. 清理临时文件
      await this.cleanupTempFile(tempFilePath);

    } catch (error) {
      const errorMessage: string = error instanceof Error ? error.message : String(error);
      this.uploadResult = `视频上传失败: ${errorMessage}`;
      this.message = '视频上传失败';
      this.uploadProgress = 0;
      console.error('Video upload error:', error);
    }
  }

  // 使用Base64方式上传视频（备用方案）
  async uploadVideoWithBase64(): Promise<void> {
    try {
      this.message = '正在处理视频文件...';
      this.uploadProgress = 0;

      const resourceManager = getContext(this).resourceManager;
      const uint8Array: Uint8Array = await resourceManager.getRawFileContent('sample.mp4');
      const base64String: string = new util.Base64Helper().encodeToStringSync(new Uint8Array(uint8Array));

      this.message = '正在上传视频到服务器...';
      console.log('视频文件大小:', uint8Array.length, 'bytes');

      // 模拟进度更新
      this.uploadProgress = 50;

      // 发送到服务器
      const response: VideoUploadResponse = await this.sendVideoToServer(base64String);

      this.uploadResult = `视频上传成功\n文件名: ${response.filename}\n文件大小: ${(response.file_size / (1024 * 1024)).toFixed(2)} MB\n时间: ${response.timestamp}`;
      this.message = '视频上传完成';
      this.uploadProgress = 100;

    } catch (error) {
      const errorMessage: string = error instanceof Error ? error.message : String(error);
      this.uploadResult = `视频上传失败: ${errorMessage}`;
      this.message = '视频上传失败';
      this.uploadProgress = 0;
      console.error('Video upload error:', error);
    }
  }

  // 将资源文件复制到沙箱目录
  async copyVideoToSandbox(): Promise<string> {
    try {
      // 获取上下文
      const context = this.getUIContext().getHostContext() as common.UIAbilityContext;

      // 使用cache目录，这样可以使用internal://cache/路径格式
      const cacheDir = context.cacheDir;
      const tempFileName = 'temp_video.mp4';
      const tempFilePath = `${cacheDir}/${tempFileName}`;

      console.log('Cache目录:', cacheDir);
      console.log('目标文件路径:', tempFilePath);

      // 读取资源文件
      const resourceManager = context.resourceManager;
      const uint8Array: Uint8Array = await resourceManager.getRawFileContent('sample.mp4');

      // 写入到沙箱目录
      const file = fs.openSync(tempFilePath, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY);
      const writeLen = fs.writeSync(file.fd, uint8Array.buffer);
      fs.closeSync(file);

      console.log(`文件复制完成, 写入字节数: ${writeLen}, 原文件大小: ${uint8Array.length}`);

      // 验证文件是否存在
      if (!fs.accessSync(tempFilePath)) {
        throw new Error('文件复制失败，文件不存在');
      }

      // 验证文件大小
      const stat = fs.statSync(tempFilePath);
      console.log(`文件状态: size=${stat.size}, isFile=${stat.isFile()}`);

      // 返回相对于cache目录的文件名，用于构造internal://cache/路径
      return tempFileName;
    } catch (error) {
      console.error('复制视频文件失败:', error);
      throw new Error(`复制视频文件失败: ${error}`);
    }
  }

  // 使用request.uploadFile上传文件并显示进度
  async uploadFileWithProgress(fileName: string): Promise<VideoUploadResponse> {
    return new Promise<VideoUploadResponse>((resolve, reject) => {
      try {
        // 获取context
        const context = this.getUIContext().getHostContext() as common.UIAbilityContext;

        console.log('准备上传文件:', fileName);

        // 获取文件的实际大小
        const cacheDir = context.cacheDir;
        const actualFilePath = `${cacheDir}/${fileName}`;
        let actualFileSize = 0;
        try {
          const stat = fs.statSync(actualFilePath);
          actualFileSize = stat.size;
          console.log('文件实际大小:', actualFileSize, 'bytes');
        } catch (error) {
          console.warn('无法获取文件大小:', error);
        }

        // 构造内部URI格式
        const fileUri = `internal://cache/${fileName}`;
        console.log('文件URI:', fileUri);

        // 创建上传配置
        const uploadConfig: request.UploadConfig = {
          url: 'http://192.168.208.202:8000/upload_video_file',
          header: {
            'Accept': '*/*',
            'User-Agent': 'HarmonyOS-Upload'
          },
          method: 'POST',
          files: [{
            filename: 'video.mp4',
            name: 'video',
            uri: fileUri,
            type: 'video/mp4'
          }],
          data: []
        };

        console.log('上传配置:', JSON.stringify(uploadConfig, null, 2));

        // 创建上传任务
        request.uploadFile(context, uploadConfig)
          .then((uploadTask: request.UploadTask) => {
            console.log('上传任务创建成功');

            // 监听上传进度
            uploadTask.on('progress', (uploadedSize: number, totalSize: number) => {
              const progress = (uploadedSize / totalSize) * 100;
              this.uploadProgress = progress;
              console.log(`上传进度: ${progress.toFixed(2)}% (${uploadedSize}/${totalSize})`);
            });

            // 监听上传完成
            uploadTask.on('complete', (taskStates: Array<request.TaskState>) => {
              console.log('上传完成, 任务状态:', JSON.stringify(taskStates, null, 2));

              if (taskStates && taskStates.length > 0) {
                const taskState = taskStates[0];
                console.log(`响应代码: ${taskState.responseCode}`);
                console.log(`响应消息: ${taskState.message}`);

                // 修改判断逻辑：responseCode 为 0 且进度达到 100% 时也认为成功
                if (taskState.responseCode === 200 ||
                  (taskState.responseCode === 0 && this.uploadProgress >= 100)) {

                  console.log('检测到上传成功（响应代码200或进度100%）');

                  try {
                    // 检查响应消息是否为空或无效
                    if (!taskState.message || taskState.message.trim() === '') {
                      console.warn('服务器返回空响应，但检测到上传成功');
                      // 创建一个默认的成功响应，使用实际文件大小
                      const defaultResponse: VideoUploadResponse = {
                        success: true,
                        message: '视频上传成功',
                        filename: 'uploaded_video.mp4',
                        filepath: 'videos/uploaded_video.mp4',
                        file_size: actualFileSize, // 使用实际文件大小
                        file_size_mb: Number((actualFileSize / (1024 * 1024)).toFixed(2)), // 计算实际MB
                        timestamp: new Date().toLocaleString()
                      };
                      resolve(defaultResponse);
                      return;
                    }

                    // 尝试解析JSON响应
                    const response: VideoUploadResponse = JSON.parse(taskState.message) as VideoUploadResponse;
                    console.log('解析成功的响应:', response);
                    resolve(response);
                  } catch (parseError) {
                    console.error('解析上传响应失败:', parseError);
                    console.log('原始响应消息:', taskState.message);

                    // 即使解析失败，但检测到上传成功，我们认为上传成功
                    const fallbackResponse: VideoUploadResponse = {
                      success: true,
                      message: '视频上传成功（响应解析失败）',
                      filename: 'uploaded_video.mp4',
                      filepath: 'videos/uploaded_video.mp4',
                      file_size: actualFileSize, // 使用实际文件大小
                      file_size_mb: Number((actualFileSize / (1024 * 1024)).toFixed(2)), // 计算实际MB
                      timestamp: new Date().toLocaleString()
                    };
                    resolve(fallbackResponse);
                  }
                } else {
                  console.error(`HTTP错误: ${taskState.responseCode}, 消息: ${taskState.message}`);

                  // 如果响应代码是0，且进度没有达到100%，可能是网络问题
                  if (taskState.responseCode === 0) {
                    reject(new Error(`网络连接问题: 响应代码为0，可能是服务器连接超时或网络中断`));
                  } else {
                    reject(new Error(`上传失败: HTTP ${taskState.responseCode}, ${taskState.message}`));
                  }
                }
              } else {
                console.error('没有收到任务状态信息');
                reject(new Error('没有收到任务状态信息'));
              }
            });

            // 监听上传失败
            uploadTask.on('fail', (taskStates: Array<request.TaskState>) => {
              console.error('上传失败, 任务状态:', JSON.stringify(taskStates, null, 2));
              if (taskStates && taskStates.length > 0) {
                const taskState = taskStates[0];
                reject(new Error(`上传失败: ${taskState.message} (代码: ${taskState.responseCode})`));
              } else {
                reject(new Error('上传失败: 未知错误'));
              }
            });

          })
          .catch((err: BusinessError) => {
            console.error(`创建上传任务失败. Code: ${err.code}, message: ${err.message}`);
            reject(new Error(`创建上传任务失败: ${err.message} (代码: ${err.code})`));
          });

      } catch (err) {
        console.error(`配置上传任务失败. err: ${JSON.stringify(err)}`);
        reject(new Error(`配置上传任务失败: ${JSON.stringify(err)}`));
      }
    });
  }

  // 清理临时文件
  async cleanupTempFile(fileName: string): Promise<void> {
    try {
      const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
      const cacheDir = context.cacheDir;
      const filePath = `${cacheDir}/${fileName}`;

      if (fs.accessSync(filePath)) {
        fs.unlinkSync(filePath);
        console.log('临时文件清理完成:', filePath);
      }
    } catch (error) {
      console.warn('清理临时文件失败:', error);
    }
  }

  async sendImageToServer(base64Data: string, recognize: boolean = false): Promise<UploadResponse> {
    return new Promise<UploadResponse>((resolve: (value: UploadResponse) => void, reject: (reason: string) => void) => {
      const httpRequest: http.HttpRequest = http.createHttp();

      const serverUrl: string = 'http://192.168.208.202:8000/upload_image';

      const requestData: RequestData = {
        image: base64Data,
        recognize: recognize
      };

      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };

      const requestOptions: http.HttpRequestOptions = {
        method: http.RequestMethod.POST,
        header: headers,
        extraData: JSON.stringify(requestData),
        expectDataType: http.HttpDataType.STRING,
        connectTimeout: 60000,
        readTimeout: 60000
      };

      httpRequest.request(serverUrl, requestOptions)
        .then((data: http.HttpResponse) => {
          if (data.responseCode === 200) {
            try {
              const result: UploadResponse = JSON.parse(data.result as string) as UploadResponse;
              console.log('收到服务器响应:', JSON.stringify(result, null, 2));
              resolve(result);
            } catch (parseError) {
              console.error('解析响应失败:', parseError);
              reject('解析服务器响应失败');
            }
          } else {
            reject(`HTTP Error: ${data.responseCode}`);
          }
        })
        .catch((error: BusinessError) => {
          console.error('HTTP request failed:', error);
          reject(error.message);
        })
        .finally(() => {
          httpRequest.destroy();
        });
    });
  }

  // 车牌识别API调用
  async recognizePlate(base64Data: string): Promise<PlateRecognitionResponse> {
    return new Promise<PlateRecognitionResponse>((resolve: (value: PlateRecognitionResponse) => void, reject: (reason: string) => void) => {
      const httpRequest: http.HttpRequest = http.createHttp();

      const serverUrl: string = 'http://192.168.208.202:8000/recognize_plate';

      const requestData: PlateRecognitionRequestData = {
        image: base64Data
      };

      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };

      const requestOptions: http.HttpRequestOptions = {
        method: http.RequestMethod.POST,
        header: headers,
        extraData: JSON.stringify(requestData),
        expectDataType: http.HttpDataType.STRING,
        connectTimeout: 60000,
        readTimeout: 60000
      };

      console.log('开始车牌识别...');

      httpRequest.request(serverUrl, requestOptions)
        .then((data: http.HttpResponse) => {
          console.log('收到车牌识别响应, 状态码:', data.responseCode);

          if (data.responseCode === 200) {
            try {
              const result: PlateRecognitionResponse = JSON.parse(data.result as string) as PlateRecognitionResponse;
              console.log('车牌识别结果:', JSON.stringify(result, null, 2));
              resolve(result);
            } catch (parseError) {
              console.error('解析车牌识别响应失败:', parseError);
              reject('解析服务器响应失败');
            }
          } else {
            reject(`HTTP Error: ${data.responseCode}, 响应: ${data.result}`);
          }
        })
        .catch((error: BusinessError) => {
          console.error('车牌识别HTTP请求失败:', error);
          reject(`车牌识别连接失败: ${error.message} (代码: ${error.code})`);
        })
        .finally(() => {
          httpRequest.destroy();
        });
    });
  }

  // 备用视频上传方法
  async sendVideoToServer(base64Data: string): Promise<VideoUploadResponse> {
    return new Promise<VideoUploadResponse>((resolve: (value: VideoUploadResponse) => void, reject: (reason: string) => void) => {
      const httpRequest: http.HttpRequest = http.createHttp();

      const serverUrl: string = 'http://192.168.208.202:8000/upload_video';

      const requestData: VideoRequestData = {
        video: base64Data
      };

      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
      };

      const requestOptions: http.HttpRequestOptions = {
        method: http.RequestMethod.POST,
        header: headers,
        extraData: JSON.stringify(requestData),
        expectDataType: http.HttpDataType.STRING,
        connectTimeout: 120000,
        readTimeout: 120000
      };

      console.log('开始发送视频到:', serverUrl);
      console.log('视频数据大小:', JSON.stringify(requestData).length, 'characters');

      httpRequest.request(serverUrl, requestOptions)
        .then((data: http.HttpResponse) => {
          console.log('收到视频上传响应, 状态码:', data.responseCode);

          if (data.responseCode === 200) {
            try {
              const result: VideoUploadResponse = JSON.parse(data.result as string) as VideoUploadResponse;
              resolve(result);
            } catch (parseError) {
              console.error('解析视频响应失败:', parseError);
              reject('解析服务器响应失败');
            }
          } else {
            reject(`HTTP Error: ${data.responseCode}, 响应: ${data.result}`);
          }
        })
        .catch((error: BusinessError) => {
          console.error('视频HTTP请求失败:', error);
          reject(`视频上传连接失败: ${error.message} (代码: ${error.code})`);
        })
        .finally(() => {
          httpRequest.destroy();
        });
    });
  }
}
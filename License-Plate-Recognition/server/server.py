from flask import Flask, request, jsonify
import base64
import os
import sys
from datetime import datetime
from werkzeug.utils import secure_filename

# 添加当前目录到Python路径，以便导入main模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from main import process_image_base64
    PLATE_RECOGNITION_AVAILABLE = True
except ImportError as e:
    print(f"警告: 无法导入车牌识别模块: {e}")
    PLATE_RECOGNITION_AVAILABLE = False

app = Flask(__name__)

# 创建images目录用于存储图片
UPLOAD_FOLDER = 'images'
VIDEO_FOLDER = 'videos'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
if not os.path.exists(VIDEO_FOLDER):
    os.makedirs(VIDEO_FOLDER)

# 配置上传文件大小限制（设置为500MB）
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

# 允许的文件扩展名
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', '3gp'}

def allowed_file(filename, allowed_extensions):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def get_file_size_mb(file_path):
    """获取文件大小（MB）"""
    size_bytes = os.path.getsize(file_path)
    return round(size_bytes / (1024 * 1024), 2)

@app.route('/')
def hello_world():
    return 'Hello, World!'

@app.route('/status')
def status():
    """
    服务状态检查
    """
    try:
        status_info = {
            'status': 'running',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'plate_recognition_available': PLATE_RECOGNITION_AVAILABLE,
            'upload_folder': UPLOAD_FOLDER,
            'video_folder': VIDEO_FOLDER,
            'upload_folder_exists': os.path.exists(UPLOAD_FOLDER),
            'video_folder_exists': os.path.exists(VIDEO_FOLDER),
            'max_content_length': app.config['MAX_CONTENT_LENGTH']
        }
        
        # 检查模型文件
        model_status = {}
        if PLATE_RECOGNITION_AVAILABLE:
            model_files = [
                'yolo11n_saved_model',
                'license_plate_detector_saved_model'
            ]
            for model in model_files:
                model_status[model] = os.path.exists(model)
        
        status_info['models'] = model_status
        
        return jsonify(status_info)
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500

@app.route('/recognize_plate', methods=['POST'])
def recognize_plate():
    """
    车牌识别API
    接收base64编码的图片，返回车牌识别结果和处理后的图片
    """
    try:
        # 检查车牌识别模块是否可用
        if not PLATE_RECOGNITION_AVAILABLE:
            return jsonify({
                'success': False,
                'error': '车牌识别模块不可用，请检查模型文件和依赖'
            }), 500
        
        # 获取JSON数据
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'error': '没有提供图片数据'
            }), 400
        
        base64_image = data['image']
        
        # 调用车牌识别函数
        result = process_image_base64(base64_image, return_base64=True)
        
        if result['success']:
            # 添加时间戳和处理信息
            result['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            result['processing_time'] = 'N/A'  # 可以在后续版本中添加计时功能
            
            return jsonify(result)
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'车牌识别时发生错误: {str(e)}',
            'detected_plates': 0,
            'results': []
        }), 500

@app.route('/upload_image', methods=['POST'])
def upload_image():
    try:
        # 获取JSON数据
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({'error': '没有提供图片数据'}), 400
        
        base64_image = data['image']
        recognize = data.get('recognize', False)  # 是否进行车牌识别
        
        if ',' in base64_image:
            header, base64_image = base64_image.split(',', 1)
        
        # 解码base64图片
        try:
            image_data = base64.b64decode(base64_image)
        except Exception as e:
            return jsonify({'error': '无效的base64数据'}), 400
        
        # 生成文件名（使用时间戳）
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        filename = f'image_{timestamp}.jpg'
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        
        # 保存图片到本地
        with open(filepath, 'wb') as f:
            f.write(image_data)
        
        response_data = {
            'success': True,
            'message': '图片保存成功',
            'filename': filename,
            'filepath': filepath,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # 如果请求车牌识别
        if recognize and PLATE_RECOGNITION_AVAILABLE:
            try:
                # 进行车牌识别
                recognition_result = process_image_base64(data['image'], return_base64=True)
                response_data['recognition'] = recognition_result
            except Exception as e:
                response_data['recognition'] = {
                    'success': False,
                    'error': f'车牌识别失败: {str(e)}'
                }
        elif recognize and not PLATE_RECOGNITION_AVAILABLE:
            response_data['recognition'] = {
                'success': False,
                'error': '车牌识别模块不可用'
            }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({'error': f'保存图片时发生错误: {str(e)}'}), 500

@app.route('/upload_image_file', methods=['POST'])
def upload_image_file():
    """
    图片文件上传API（支持multipart/form-data）
    用于支持 request.uploadFile 的图片上传
    """
    try:
        # 检查是否有文件被上传
        if 'image' not in request.files:
            return jsonify({'error': '没有找到图片文件'}), 400
        
        file = request.files['image']
        
        # 检查文件名
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        # 检查文件类型
        if not allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
            return jsonify({'error': f'不支持的文件类型，支持的格式: {", ".join(ALLOWED_IMAGE_EXTENSIONS)}'}), 400
        
        # 文件名
        original_filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        filename = f'image_{timestamp}_{original_filename}'
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        
        # 保存文件
        file.save(filepath)
        
        file_size = os.path.getsize(filepath)
        
        response_data = {
            'success': True,
            'message': '图片文件上传成功',
            'filename': filename,
            'original_filename': original_filename,
            'filepath': filepath,
            'file_size': file_size,
            'file_size_mb': get_file_size_mb(filepath),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # 检查是否需要进行车牌识别
        recognize = request.form.get('recognize', 'false').lower() == 'true'
        
        if recognize and PLATE_RECOGNITION_AVAILABLE:
            try:
                # 读取保存的图片文件并转换为base64进行识别
                with open(filepath, 'rb') as img_file:
                    image_data = img_file.read()
                    base64_image = base64.b64encode(image_data).decode('utf-8')
                
                # 进行车牌识别
                recognition_result = process_image_base64(base64_image, return_base64=True)
                response_data['recognition'] = recognition_result
            except Exception as e:
                response_data['recognition'] = {
                    'success': False,
                    'error': f'车牌识别失败: {str(e)}'
                }
        elif recognize and not PLATE_RECOGNITION_AVAILABLE:
            response_data['recognition'] = {
                'success': False,
                'error': '车牌识别模块不可用'
            }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({'error': f'上传图片文件时发生错误: {str(e)}'}), 500

@app.route('/upload_video', methods=['POST'])
def upload_video():
    try:
        # 获取JSON数据
        data = request.get_json()
        
        if not data or 'video' not in data:
            return jsonify({'error': '没有提供视频数据'}), 400
        
        base64_video = data['video']
        
        # 如果base64字符串包含头部信息，需要去除
        if ',' in base64_video:
            header, base64_video = base64_video.split(',', 1)
        
        # 解码base64视频
        try:
            video_data = base64.b64decode(base64_video)
        except Exception as e:
            return jsonify({'error': '无效的base64数据'}), 400
        
        # 生成文件名（使用时间戳）
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        filename = f'video_{timestamp}.mp4'
        filepath = os.path.join(VIDEO_FOLDER, filename)
        
        # 保存视频到本地
        with open(filepath, 'wb') as f:
            f.write(video_data)
        
        return jsonify({
            'success': True,
            'message': '视频保存成功',
            'filename': filename,
            'filepath': filepath,
            'file_size': len(video_data),
            'file_size_mb': round(len(video_data) / (1024 * 1024), 2),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        return jsonify({'error': f'保存视频时发生错误: {str(e)}'}), 500

@app.route('/upload_video_file', methods=['POST'])
def upload_video_file():
    """
    视频文件上传API（支持multipart/form-data）
    用于支持 request.uploadFile 的大视频文件上传
    """
    try:
        # 检查是否有文件被上传
        if 'video' not in request.files:
            return jsonify({'error': '没有找到视频文件'}), 400
        
        file = request.files['video']
        
        # 检查文件名
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        # 检查文件类型
        if not allowed_file(file.filename, ALLOWED_VIDEO_EXTENSIONS):
            return jsonify({'error': f'不支持的文件类型，支持的格式: {", ".join(ALLOWED_VIDEO_EXTENSIONS)}'}), 400
        
        # 文件名
        original_filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        filename = f'video_{timestamp}_{original_filename}'
        filepath = os.path.join(VIDEO_FOLDER, filename)
        
        # 保存文件（支持大文件流式保存）
        try:
            file.save(filepath)
            print(f"视频文件保存成功: {filepath}")
        except Exception as save_error:
            print(f"保存文件时出错: {save_error}")
            return jsonify({'error': f'保存文件失败: {str(save_error)}'}), 500
        
        # 获取文件信息
        file_size = os.path.getsize(filepath)
        file_size_mb = get_file_size_mb(filepath)
        
        print(f"文件大小: {file_size} bytes ({file_size_mb} MB)")
        
        response_data = {
            'success': True,
            'message': '视频文件上传成功',
            'filename': filename,
            'original_filename': original_filename,
            'filepath': filepath,
            'file_size': file_size,
            'file_size_mb': file_size_mb,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"上传视频文件时发生错误: {e}")
        return jsonify({'error': f'上传视频文件时发生错误: {str(e)}'}), 500

@app.route('/list_files', methods=['GET'])
def list_files():
    """
    列出已上传的文件
    """
    try:
        file_type = request.args.get('type', 'all')  # all, image, video
        
        files_info = []
        
        # 列出图片文件
        if file_type in ['all', 'image']:
            if os.path.exists(UPLOAD_FOLDER):
                for filename in os.listdir(UPLOAD_FOLDER):
                    filepath = os.path.join(UPLOAD_FOLDER, filename)
                    if os.path.isfile(filepath):
                        files_info.append({
                            'filename': filename,
                            'type': 'image',
                            'filepath': filepath,
                            'file_size': os.path.getsize(filepath),
                            'file_size_mb': get_file_size_mb(filepath),
                            'modified_time': datetime.fromtimestamp(os.path.getmtime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
                        })
        
        # 列出视频文件
        if file_type in ['all', 'video']:
            if os.path.exists(VIDEO_FOLDER):
                for filename in os.listdir(VIDEO_FOLDER):
                    filepath = os.path.join(VIDEO_FOLDER, filename)
                    if os.path.isfile(filepath):
                        files_info.append({
                            'filename': filename,
                            'type': 'video',
                            'filepath': filepath,
                            'file_size': os.path.getsize(filepath),
                            'file_size_mb': get_file_size_mb(filepath),
                            'modified_time': datetime.fromtimestamp(os.path.getmtime(filepath)).strftime('%Y-%m-%d %H:%M:%S')
                        })
        
        # 按修改时间排序
        files_info.sort(key=lambda x: x['modified_time'], reverse=True)
        
        return jsonify({
            'success': True,
            'file_count': len(files_info),
            'files': files_info,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        return jsonify({'error': f'获取文件列表时发生错误: {str(e)}'}), 500


@app.errorhandler(413)
def too_large(e):
    """处理文件过大错误"""
    return jsonify({'error': '文件太大，请上传小于500MB的文件'}), 413

if __name__ == '__main__':
    print(f"服务器启动...")
    print(f"图片保存目录: {UPLOAD_FOLDER}")
    print(f"视频保存目录: {VIDEO_FOLDER}")
    print(f"最大文件大小: {app.config['MAX_CONTENT_LENGTH'] / (1024*1024)} MB")
    print(f"车牌识别模块可用: {PLATE_RECOGNITION_AVAILABLE}")
    app.run(debug=True, host='0.0.0.0', port=8000)
import os
import cv2
import numpy as np
import ast
import argparse
import base64
import io
from scipy.interpolate import interp1d

from sort import *
from util import get_car, read_license_plate
from tf_yolo import TFDetector


def draw_border(img, top_left, bottom_right, color=(0, 255, 0), thickness=10, line_length_x=200, line_length_y=200):
    """绘制车辆边框"""
    x1, y1 = top_left
    x2, y2 = bottom_right

    cv2.line(img, (x1, y1), (x1, y1 + line_length_y), color, thickness)  #-- top-left
    cv2.line(img, (x1, y1), (x1 + line_length_x, y1), color, thickness)

    cv2.line(img, (x1, y2), (x1, y2 - line_length_y), color, thickness)  #-- bottom-left
    cv2.line(img, (x1, y2), (x1 + line_length_x, y2), color, thickness)

    cv2.line(img, (x2, y1), (x2 - line_length_x, y1), color, thickness)  #-- top-right
    cv2.line(img, (x2, y1), (x2, y1 + line_length_y), color, thickness)

    cv2.line(img, (x2, y2), (x2, y2 - line_length_y), color, thickness)  #-- bottom-right
    cv2.line(img, (x2, y2), (x2 - line_length_x, y2), color, thickness)

    return img


def interpolate_bounding_boxes(data):
    """
    Interpolate missing bounding boxes for tracked vehicles.
    
    Args:
        data (list): List of detection data dictionaries
        
    Returns:
        list: List of interpolated data dictionaries
    """
    if not data:
        return []
    
    # Extract necessary data columns from input data
    frame_numbers = np.array([int(row['frame_nmr']) for row in data])
    car_ids = np.array([int(float(row['car_id'])) for row in data])
    car_bboxes = np.array([list(map(float, row['car_bbox'][1:-1].split())) for row in data])
    license_plate_bboxes = np.array([list(map(float, row['license_plate_bbox'][1:-1].split())) for row in data])

    interpolated_data = []
    unique_car_ids = np.unique(car_ids)
    
    for car_id in unique_car_ids:
        frame_numbers_ = [p['frame_nmr'] for p in data if int(float(p['car_id'])) == int(float(car_id))]
        print(f"Processing car_id {car_id} with frames: {frame_numbers_}")

        # Filter data for a specific car ID
        car_mask = car_ids == car_id
        car_frame_numbers = frame_numbers[car_mask]
        car_bboxes_interpolated = []
        license_plate_bboxes_interpolated = []

        first_frame_number = car_frame_numbers[0]
        last_frame_number = car_frame_numbers[-1]

        for i in range(len(car_bboxes[car_mask])):
            frame_number = car_frame_numbers[i]
            car_bbox = car_bboxes[car_mask][i]
            license_plate_bbox = license_plate_bboxes[car_mask][i]

            if i > 0:
                prev_frame_number = car_frame_numbers[i-1]
                prev_car_bbox = car_bboxes_interpolated[-1]
                prev_license_plate_bbox = license_plate_bboxes_interpolated[-1]

                if frame_number - prev_frame_number > 1:
                    # Interpolate missing frames' bounding boxes
                    frames_gap = frame_number - prev_frame_number
                    x = np.array([prev_frame_number, frame_number])
                    x_new = np.linspace(prev_frame_number, frame_number, num=frames_gap, endpoint=False)
                    interp_func = interp1d(x, np.vstack((prev_car_bbox, car_bbox)), axis=0, kind='linear')
                    interpolated_car_bboxes = interp_func(x_new)
                    interp_func = interp1d(x, np.vstack((prev_license_plate_bbox, license_plate_bbox)), axis=0, kind='linear')
                    interpolated_license_plate_bboxes = interp_func(x_new)

                    car_bboxes_interpolated.extend(interpolated_car_bboxes[1:])
                    license_plate_bboxes_interpolated.extend(interpolated_license_plate_bboxes[1:])

            car_bboxes_interpolated.append(car_bbox)
            license_plate_bboxes_interpolated.append(license_plate_bbox)

        for i in range(len(car_bboxes_interpolated)):
            frame_number = first_frame_number + i
            row = {}
            row['frame_nmr'] = str(frame_number)
            row['car_id'] = str(car_id)
            row['car_bbox'] = ' '.join(map(str, car_bboxes_interpolated[i]))
            row['license_plate_bbox'] = ' '.join(map(str, license_plate_bboxes_interpolated[i]))

            if str(frame_number) not in frame_numbers_:
                # Imputed row, set the following fields to '0'
                row['license_plate_bbox_score'] = '0'
                row['license_number'] = '0'
                row['license_number_score'] = '0'
            else:
                # Original row, retrieve values from the input data if available
                original_row = [p for p in data if int(p['frame_nmr']) == frame_number and int(float(p['car_id'])) == int(float(car_id))][0]
                row['license_plate_bbox_score'] = original_row['license_plate_bbox_score'] if 'license_plate_bbox_score' in original_row else '0'
                row['license_number'] = original_row['license_number'] if 'license_number' in original_row else '0'
                row['license_number_score'] = original_row['license_number_score'] if 'license_number_score' in original_row else '0'

            interpolated_data.append(row)

    return interpolated_data


def results_to_data_list(results):
    """
    Convert results dictionary to list format for interpolation.
    
    Args:
        results (dict): Results dictionary from main processing
        
    Returns:
        list: List of data dictionaries
    """
    data = []
    for frame_nmr in results.keys():
        for car_id in results[frame_nmr].keys():
            if 'car' in results[frame_nmr][car_id].keys() and \
               'license_plate' in results[frame_nmr][car_id].keys() and \
               'text' in results[frame_nmr][car_id]['license_plate'].keys():
                
                row = {
                    'frame_nmr': str(frame_nmr),
                    'car_id': str(car_id),
                    'car_bbox': '[{} {} {} {}]'.format(
                        results[frame_nmr][car_id]['car']['bbox'][0],
                        results[frame_nmr][car_id]['car']['bbox'][1],
                        results[frame_nmr][car_id]['car']['bbox'][2],
                        results[frame_nmr][car_id]['car']['bbox'][3]),
                    'license_plate_bbox': '[{} {} {} {}]'.format(
                        results[frame_nmr][car_id]['license_plate']['bbox'][0],
                        results[frame_nmr][car_id]['license_plate']['bbox'][1],
                        results[frame_nmr][car_id]['license_plate']['bbox'][2],
                        results[frame_nmr][car_id]['license_plate']['bbox'][3]),
                    'license_plate_bbox_score': str(results[frame_nmr][car_id]['license_plate']['bbox_score']),
                    'license_number': results[frame_nmr][car_id]['license_plate']['text'],
                    'license_number_score': str(results[frame_nmr][car_id]['license_plate']['text_score'])
                }
                data.append(row)
    return data


def data_to_dict(interpolated_data):
    """
    将插值后的数据列表转换为便于处理的字典结构
    
    Args:
        interpolated_data (list): 插值后的数据列表
        
    Returns:
        dict: 包含数据的字典结构
    """
    data_dict = {
        'frame_nmr': [],
        'car_id': [],
        'car_bbox': [],
        'license_plate_bbox': [],
        'license_number_score': [],
        'license_number': []
    }
    
    for row in interpolated_data:
        data_dict['frame_nmr'].append(int(row['frame_nmr']))
        data_dict['car_id'].append(row['car_id'])
        data_dict['car_bbox'].append(row['car_bbox'])
        data_dict['license_plate_bbox'].append(row['license_plate_bbox'])
        data_dict['license_number_score'].append(float(row['license_number_score']))
        data_dict['license_number'].append(row['license_number'])
    
    return data_dict


def get_rows_by_frame(data_dict, frame_nmr):
    """获取指定帧的所有行数据"""
    rows = []
    for i, frame in enumerate(data_dict['frame_nmr']):
        if frame == frame_nmr:
            row = {}
            for key in data_dict:
                row[key] = data_dict[key][i]
            rows.append(row)
    return rows


def get_rows_by_car_id(data_dict, car_id):
    """获取指定车辆ID的所有行数据"""
    rows = []
    for i, cid in enumerate(data_dict['car_id']):
        if cid == car_id:
            row = {}
            for key in data_dict:
                row[key] = data_dict[key][i]
            rows.append(row)
    return rows


def get_unique_car_ids(data_dict):
    """获取所有唯一的车辆ID"""
    return list(set(data_dict['car_id']))


def visualize_results(interpolated_data, video_path='sample.mp4'):
    """
    直接从数据进行可视化，无需CSV文件
    
    Args:
        interpolated_data (list): 插值后的数据列表
    """
    print("开始可视化处理...")
    
    # 将数据转换为便于处理的格式
    results_dict = data_to_dict(interpolated_data)
    
    # load video
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f'Failed to open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or np.isnan(fps):
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        # Try to read one frame to infer size
        pos_backup = cap.get(cv2.CAP_PROP_POS_FRAMES)
        ok, fr0 = cap.read()
        if ok:
            height, width = fr0.shape[:2]
        # restore to beginning
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos_backup)
        if width <= 0 or height <= 0:
            raise RuntimeError('Failed to determine video width/height')

    # Try to open mp4 writer; fallback to avi if needed
    out_path = './out.mp4'
    fourcc_candidates = ['mp4v', 'avc1']
    out = None
    for fcc in fourcc_candidates:
        fourcc = cv2.VideoWriter_fourcc(*fcc)
        out = cv2.VideoWriter(out_path, fourcc, float(fps), (width, height))
        if out is not None and out.isOpened():
            break
        if out is not None:
            out.release()
            out = None

    if out is None or not out.isOpened():
        # Fallback to AVI/XVID
        out_path = './out.avi'
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(out_path, fourcc, float(fps), (width, height))
        if out is None or not out.isOpened():
            raise RuntimeError('Failed to create VideoWriter for both MP4 and AVI. Please ensure codecs are available.')

    # 构建车牌信息字典
    license_plate = {}
    unique_car_ids = get_unique_car_ids(results_dict)
    
    for car_id in unique_car_ids:
        car_rows = get_rows_by_car_id(results_dict, car_id)
        
        # 找到该车辆得分最高的车牌
        max_score = -1
        best_row = None
        for row in car_rows:
            if row['license_number_score'] > max_score:
                max_score = row['license_number_score']
                best_row = row
        
        if best_row:
            license_plate[car_id] = {
                'license_crop': None,
                'license_plate_number': best_row['license_number']
            }
            
            # 定位到对应帧并提取车牌图像
            cap.set(cv2.CAP_PROP_POS_FRAMES, best_row['frame_nmr'])
            ret, frame = cap.read()
            
            if ret:
                # 解析边界框坐标
                bbox_str = best_row['license_plate_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
                x1, y1, x2, y2 = ast.literal_eval(bbox_str)
                
                # 提取车牌区域
                license_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
                if license_crop.size > 0:  # 确保裁剪区域有效
                    license_crop = cv2.resize(license_crop, (int((x2 - x1) * 400 / (y2 - y1)), 400))
                    license_plate[car_id]['license_crop'] = license_crop

    frame_nmr = -1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # 处理视频帧
    ret = True
    while ret:
        ret, frame = cap.read()
        frame_nmr += 1
        if ret:
            frame_rows = get_rows_by_frame(results_dict, frame_nmr)
            
            for row in frame_rows:
                # 绘制车辆边框
                car_bbox_str = row['car_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
                car_x1, car_y1, car_x2, car_y2 = ast.literal_eval(car_bbox_str)
                draw_border(frame, (int(car_x1), int(car_y1)), (int(car_x2), int(car_y2)), (0, 255, 0), 25,
                            line_length_x=200, line_length_y=200)

                # 绘制车牌边框
                lp_bbox_str = row['license_plate_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ',')
                x1, y1, x2, y2 = ast.literal_eval(lp_bbox_str)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 12)

                # 添加车牌图像和文字
                car_id = row['car_id']
                if car_id in license_plate and license_plate[car_id]['license_crop'] is not None:
                    license_crop = license_plate[car_id]['license_crop']
                    H, W, _ = license_crop.shape

                    try:
                        # 在车辆上方显示车牌图像
                        frame[int(car_y1) - H - 100:int(car_y1) - 100,
                              int((car_x2 + car_x1 - W) / 2):int((car_x2 + car_x1 + W) / 2), :] = license_crop

                        # 添加白色背景
                        frame[int(car_y1) - H - 400:int(car_y1) - H - 100,
                              int((car_x2 + car_x1 - W) / 2):int((car_x2 + car_x1 + W) / 2), :] = (255, 255, 255)

                        # 添加车牌号码文字
                        license_text = license_plate[car_id]['license_plate_number']
                        (text_width, text_height), _ = cv2.getTextSize(
                            license_text,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            4.3,
                            17)

                        cv2.putText(frame,
                                    license_text,
                                    (int((car_x2 + car_x1 - text_width) / 2), int(car_y1 - H - 250 + (text_height / 2))),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    4.3,
                                    (0, 0, 0),
                                    17)

                    except:
                        pass

            # 确保输出帧尺寸匹配
            if frame.shape[1] != width or frame.shape[0] != height:
                frame_out = cv2.resize(frame, (width, height))
            else:
                frame_out = frame
            out.write(frame_out)
            
            # 可选：显示处理进度
            if frame_nmr % 30 == 0:
                print(f"已处理帧: {frame_nmr}")

    out.release()
    cap.release()
    print(f"视频处理完成。输出文件保存为: {out_path}")


def process_image_base64(base64_image, return_base64=True):
    """
    处理base64编码的图片进行车牌检测
    
    Args:
        base64_image (str): base64编码的图片数据
        return_base64 (bool): 是否返回base64编码的结果图片
    
    Returns:
        dict: 包含检测结果和base64图片的字典
    """
    try:
        # 如果base64字符串包含头部信息，需要去除
        if ',' in base64_image:
            header, base64_image = base64_image.split(',', 1)
        
        # 解码base64图片
        image_data = base64.b64decode(base64_image)
        
        # 将字节数据转换为numpy数组
        nparr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise ValueError("无法解码图片数据")
        
        print(f"图片尺寸: {frame.shape}")
        
        # 初始化检测器
        vehicle_env = os.getenv('VEHICLE_MODEL_PATH')
        lp_env = os.getenv('LP_MODEL_PATH')

        vehicle_default = 'yolo11n_saved_model' if os.path.isdir('yolo11n_saved_model') else 'yolo11n.pb'
        lp_default = 'license_plate_detector_saved_model' if os.path.isdir('license_plate_detector_saved_model') else 'license_plate_detector.pb'

        vehicle_path = vehicle_env or vehicle_default
        lp_path = lp_env or lp_default

        veh_input = int(os.getenv('VEHICLE_INPUT', '640'))
        lp_input = int(os.getenv('LP_INPUT', '640'))
        veh_conf = float(os.getenv('VEHICLE_CONF', '0.2'))
        lp_conf = float(os.getenv('LP_CONF', '0.2'))
        veh_iou = float(os.getenv('VEHICLE_IOU', '0.5'))
        lp_iou = float(os.getenv('LP_IOU', '0.5'))

        coco_detector = TFDetector(vehicle_path, input_size=veh_input, conf_thres=veh_conf, iou_thres=veh_iou)
        license_plate_detector = TFDetector(lp_path, input_size=lp_input, conf_thres=lp_conf, iou_thres=lp_iou)

        # 车辆类别
        _veh_env = os.getenv('VEHICLE_CLASSES')
        if _veh_env:
            vehicles = [int(x) for x in _veh_env.split(',') if x.strip().isdigit()]
            if not vehicles:
                vehicles = [2, 3, 5, 7]
        else:
            vehicles = [2, 3, 5, 7]

        # 检测车辆
        dets = coco_detector.predict(frame)
        detections_ = []
        for x1, y1, x2, y2, score, class_id in dets:
            if int(class_id) in vehicles:
                detections_.append([x1, y1, x2, y2, score])

        print(f"检测到 {len(detections_)} 辆车辆")

        # 检测车牌
        license_plates = license_plate_detector.predict(frame)
        print(f"检测到 {len(license_plates)} 个车牌")

        results = []
        result_frame = frame.copy()

        # 处理每个检测到的车牌
        for lp_idx, (x1, y1, x2, y2, score, class_id) in enumerate(license_plates):
            # 为车牌分配车辆（简化版本，不使用跟踪）
            assigned_vehicle = None
            min_distance = float('inf')
            
            # 找到最接近的车辆
            for det in detections_:
                vx1, vy1, vx2, vy2, vscore = det
                # 检查车牌是否在车辆框内
                if x1 >= vx1 and y1 >= vy1 and x2 <= vx2 and y2 <= vy2:
                    # 计算距离（车牌中心到车辆中心）
                    lp_center_x = (x1 + x2) / 2
                    lp_center_y = (y1 + y2) / 2
                    v_center_x = (vx1 + vx2) / 2
                    v_center_y = (vy1 + vy2) / 2
                    
                    distance = np.sqrt((lp_center_x - v_center_x)**2 + (lp_center_y - v_center_y)**2)
                    if distance < min_distance:
                        min_distance = distance
                        assigned_vehicle = det

            if assigned_vehicle is not None:
                vx1, vy1, vx2, vy2, vscore = assigned_vehicle
                
                # 裁剪车牌区域
                lp_crop = frame[int(y1):int(y2), int(x1): int(x2), :]
                
                if lp_crop.size > 0:
                    # 车牌文字识别
                    lp_crop_gray = cv2.cvtColor(lp_crop, cv2.COLOR_BGR2GRAY)
                    tries = []
                    tries.append(cv2.threshold(lp_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)[1])
                    tries.append(cv2.adaptiveThreshold(lp_crop_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 7))
                    tries.append(cv2.adaptiveThreshold(lp_crop_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3))

                    license_plate_text, license_plate_text_score = None, None
                    for cand in tries:
                        t, s = read_license_plate(cand)
                        if t is not None:
                            license_plate_text, license_plate_text_score = t, s
                            break

                    if license_plate_text is not None:
                        result = {
                            'car_bbox': [float(vx1), float(vy1), float(vx2), float(vy2)],
                            'car_score': float(vscore),
                            'license_plate_bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'license_plate_score': float(score),
                            'license_plate_text': license_plate_text,
                            'license_plate_text_score': float(license_plate_text_score)
                        }
                        results.append(result)
                        
                        print(f"识别到车牌: {license_plate_text} (置信度: {license_plate_text_score:.3f})")
                        
                        # 在图片上绘制检测结果
                        # 绘制车辆边框
                        draw_border(result_frame, (int(vx1), int(vy1)), (int(vx2), int(vy2)), (0, 255, 0), 25,
                                   line_length_x=200, line_length_y=200)
                        
                        # 绘制车牌边框
                        cv2.rectangle(result_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 12)
                        
                        # 添加车牌文字
                        text_size = cv2.getTextSize(license_plate_text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 3)[0]
                        text_x = int(x1)
                        text_y = int(y1) - 10
                        
                        # 确保文字不超出图片边界
                        if text_y < text_size[1]:
                            text_y = int(y2) + text_size[1] + 10
                        
                        # 添加白色背景
                        cv2.rectangle(result_frame, 
                                    (text_x, text_y - text_size[1] - 5), 
                                    (text_x + text_size[0] + 10, text_y + 5), 
                                    (255, 255, 255), -1)
                        
                        # 添加文字
                        cv2.putText(result_frame, license_plate_text, 
                                  (text_x + 5, text_y), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 3)

        # 准备返回数据
        return_data = {
            'success': True,
            'detected_plates': len(results),
            'results': results,
            'message': f'成功识别到 {len(results)} 个车牌'
        }
        
        # 如果需要返回base64编码的结果图片
        if return_base64:
            # 将结果图片编码为base64
            _, buffer = cv2.imencode('.jpg', result_frame)
            result_base64 = base64.b64encode(buffer).decode('utf-8')
            return_data['result_image'] = f"data:image/jpeg;base64,{result_base64}"
        
        print(f"处理完成！共识别到 {len(results)} 个车牌")
        return return_data
        
    except Exception as e:
        print(f"处理图片时发生错误: {str(e)}")
        return {
            'success': False,
            'error': str(e),
            'detected_plates': 0,
            'results': []
        }


def process_image(image_path, output_path=None):
    """
    处理单张图片的车牌检测
    
    Args:
        image_path (str): 输入图片路径
        output_path (str): 输出图片路径，如果为None则保存为原文件名_result.jpg
    
    Returns:
        dict: 检测结果
    """
    print(f"开始处理图片: {image_path}")
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片文件不存在: {image_path}")
    
    # 读取图片
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"无法读取图片文件: {image_path}")
    
    # 设置输出路径
    if output_path is None:
        base_name = os.path.splitext(image_path)[0]
        output_path = f"{base_name}_result.jpg"
    
    # 初始化检测器
    vehicle_env = os.getenv('VEHICLE_MODEL_PATH')
    lp_env = os.getenv('LP_MODEL_PATH')

    vehicle_default = 'yolo11n_saved_model' if os.path.isdir('yolo11n_saved_model') else 'yolo11n.pb'
    lp_default = 'license_plate_detector_saved_model' if os.path.isdir('license_plate_detector_saved_model') else 'license_plate_detector.pb'

    vehicle_path = vehicle_env or vehicle_default
    lp_path = lp_env or lp_default

    veh_input = int(os.getenv('VEHICLE_INPUT', '640'))
    lp_input = int(os.getenv('LP_INPUT', '640'))
    veh_conf = float(os.getenv('VEHICLE_CONF', '0.2'))
    lp_conf = float(os.getenv('LP_CONF', '0.2'))
    veh_iou = float(os.getenv('VEHICLE_IOU', '0.5'))
    lp_iou = float(os.getenv('LP_IOU', '0.5'))

    coco_detector = TFDetector(vehicle_path, input_size=veh_input, conf_thres=veh_conf, iou_thres=veh_iou)
    license_plate_detector = TFDetector(lp_path, input_size=lp_input, conf_thres=lp_conf, iou_thres=lp_iou)

    # 车辆类别
    _veh_env = os.getenv('VEHICLE_CLASSES')
    if _veh_env:
        vehicles = [int(x) for x in _veh_env.split(',') if x.strip().isdigit()]
        if not vehicles:
            vehicles = [2, 3, 5, 7]
    else:
        vehicles = [2, 3, 5, 7]

    # 检测车辆
    dets = coco_detector.predict(frame)
    detections_ = []
    for x1, y1, x2, y2, score, class_id in dets:
        if int(class_id) in vehicles:
            detections_.append([x1, y1, x2, y2, score])

    print(f"检测到 {len(detections_)} 辆车辆")

    # 检测车牌
    license_plates = license_plate_detector.predict(frame)
    print(f"检测到 {len(license_plates)} 个车牌")

    results = []
    result_frame = frame.copy()

    # 处理每个检测到的车牌
    for lp_idx, (x1, y1, x2, y2, score, class_id) in enumerate(license_plates):
        # 为车牌分配车辆（简化版本，不使用跟踪）
        assigned_vehicle = None
        min_distance = float('inf')
        
        # 找到最接近的车辆
        for det in detections_:
            vx1, vy1, vx2, vy2, vscore = det
            # 检查车牌是否在车辆框内
            if x1 >= vx1 and y1 >= vy1 and x2 <= vx2 and y2 <= vy2:
                # 计算距离（车牌中心到车辆中心）
                lp_center_x = (x1 + x2) / 2
                lp_center_y = (y1 + y2) / 2
                v_center_x = (vx1 + vx2) / 2
                v_center_y = (vy1 + vy2) / 2
                
                distance = np.sqrt((lp_center_x - v_center_x)**2 + (lp_center_y - v_center_y)**2)
                if distance < min_distance:
                    min_distance = distance
                    assigned_vehicle = det

        if assigned_vehicle is not None:
            vx1, vy1, vx2, vy2, vscore = assigned_vehicle
            
            # 裁剪车牌区域
            lp_crop = frame[int(y1):int(y2), int(x1): int(x2), :]
            
            if lp_crop.size > 0:
                # 车牌文字识别
                lp_crop_gray = cv2.cvtColor(lp_crop, cv2.COLOR_BGR2GRAY)
                tries = []
                tries.append(cv2.threshold(lp_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)[1])
                tries.append(cv2.adaptiveThreshold(lp_crop_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 7))
                tries.append(cv2.adaptiveThreshold(lp_crop_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3))

                license_plate_text, license_plate_text_score = None, None
                for cand in tries:
                    t, s = read_license_plate(cand)
                    if t is not None:
                        license_plate_text, license_plate_text_score = t, s
                        break

                if license_plate_text is not None:
                    result = {
                        'car_bbox': [vx1, vy1, vx2, vy2],
                        'car_score': vscore,
                        'license_plate_bbox': [x1, y1, x2, y2],
                        'license_plate_score': score,
                        'license_plate_text': license_plate_text,
                        'license_plate_text_score': license_plate_text_score
                    }
                    results.append(result)
                    
                    print(f"识别到车牌: {license_plate_text} (置信度: {license_plate_text_score:.3f})")
                    
                    # 在图片上绘制检测结果
                    # 绘制车辆边框
                    draw_border(result_frame, (int(vx1), int(vy1)), (int(vx2), int(vy2)), (0, 255, 0), 25,
                               line_length_x=200, line_length_y=200)
                    
                    # 绘制车牌边框
                    cv2.rectangle(result_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 12)
                    
                    # 添加车牌文字
                    text_size = cv2.getTextSize(license_plate_text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 3)[0]
                    text_x = int(x1)
                    text_y = int(y1) - 10
                    
                    # 确保文字不超出图片边界
                    if text_y < text_size[1]:
                        text_y = int(y2) + text_size[1] + 10
                    
                    # 添加白色背景
                    cv2.rectangle(result_frame, 
                                (text_x, text_y - text_size[1] - 5), 
                                (text_x + text_size[0] + 10, text_y + 5), 
                                (255, 255, 255), -1)
                    
                    # 添加文字
                    cv2.putText(result_frame, license_plate_text, 
                              (text_x + 5, text_y), 
                              cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 3)

    # 保存结果图片
    cv2.imwrite(output_path, result_frame)
    print(f"处理完成！结果已保存到: {output_path}")
    print(f"共识别到 {len(results)} 个车牌")
    
    return {
        'results': results,
        'output_path': output_path,
        'detected_plates': len(results)
    }


def main():
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description='车牌检测系统')
    parser.add_argument('--mode', choices=['video', 'image'], default='video',
                       help='处理模式: video 处理视频, image 处理图片')
    parser.add_argument('--input', type=str, 
                       help='输入文件路径（视频文件或图片文件）')
    parser.add_argument('--output', type=str,
                       help='输出文件路径（可选）')
    
    args = parser.parse_args()
    
    # 如果指定了图片模式，调用图片处理函数
    if args.mode == 'image':
        if not args.input:
            print("错误: 图片模式需要指定 --input 参数")
            return
        
        try:
            result = process_image(args.input, args.output)
            print(f"图片处理成功完成！")
            print(f"检测结果: {result['detected_plates']} 个车牌")
            print(f"输出文件: {result['output_path']}")
            return result
        except Exception as e:
            print(f"图片处理失败: {str(e)}")
            return None
    
    # 原有的视频处理代码
    print("开始视频处理模式...")
    
    # 如果指定了输入视频文件，使用指定的文件，否则使用默认的 sample.mp4
    video_path = args.input if args.input else './sample.mp4'
    
    if not os.path.exists(video_path):
        print(f"错误: 视频文件不存在: {video_path}")
        return None
    results = {}

    mot_tracker = Sort()

    # load TF models (SavedModel directory or .pb)
    # You can override paths via environment variables VEHICLE_MODEL_PATH and LP_MODEL_PATH
    vehicle_env = os.getenv('VEHICLE_MODEL_PATH')
    lp_env = os.getenv('LP_MODEL_PATH')

    # Prefer SavedModel directories in workspace; fallback to .pb if not found
    vehicle_default = 'yolo11n_saved_model' if os.path.isdir('yolo11n_saved_model') else 'yolo11n.pb'
    lp_default = 'license_plate_detector_saved_model' if os.path.isdir('license_plate_detector_saved_model') else 'license_plate_detector.pb'

    vehicle_path = vehicle_env or vehicle_default
    lp_path = lp_env or lp_default

    # Allow tuning thresholds/input via env; defaults are permissive to get candidates
    veh_input = int(os.getenv('VEHICLE_INPUT', '640'))
    lp_input = int(os.getenv('LP_INPUT', '640'))
    veh_conf = float(os.getenv('VEHICLE_CONF', '0.2'))
    lp_conf = float(os.getenv('LP_CONF', '0.2'))
    veh_iou = float(os.getenv('VEHICLE_IOU', '0.5'))
    lp_iou = float(os.getenv('LP_IOU', '0.5'))

    # Adjust input_size to match your export if needed; keep conf relatively low first
    coco_detector = TFDetector(vehicle_path, input_size=veh_input, conf_thres=veh_conf, iou_thres=veh_iou)
    license_plate_detector = TFDetector(lp_path, input_size=lp_input, conf_thres=lp_conf, iou_thres=lp_iou)

    # load video
    cap = cv2.VideoCapture(video_path)

    # Vehicle classes (default COCO: car=2, motorcycle=3, bus=5, truck=7); override via env VEHICLE_CLASSES
    _veh_env = os.getenv('VEHICLE_CLASSES')
    if _veh_env:
        vehicles = [int(x) for x in _veh_env.split(',') if x.strip().isdigit()]
        if not vehicles:
            vehicles = [2, 3, 5, 7]
    else:
        vehicles = [2, 3, 5, 7]

    # Debug options
    DEBUG = os.getenv('DEBUG_ALPR', '0') == '1'
    DEBUG_ALL_CLASSES = os.getenv('DEBUG_ALL_CLASSES', '0') == '1'
    MAX_FRAMES = int(os.getenv('MAX_FRAMES', '0'))  # 0 means all
    os.makedirs('debug', exist_ok=True) if DEBUG else None

    # read frames
    frame_nmr = -1
    ret = True
    while ret:
        frame_nmr += 1
        ret, frame = cap.read()
        if ret:
            results[frame_nmr] = {}
            # detect vehicles
            dets = coco_detector.predict(frame)
            if DEBUG and frame_nmr < 10:
                print(f"[DBG] frame {frame_nmr}: raw vehicle dets={len(dets)}")
                # Print a small sample and class histogram for diagnostics
                if len(dets):
                    # sample first up to 5 detections
                    sample = dets[:5]
                    print("[DBG] vehicle det samples (x1,y1,x2,y2,score,cls):",
                          [tuple(map(lambda v: round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v, s)) for s in sample])
                    # histogram
                    cls_vals = [int(c) for *_, c in dets]
                    hist = {}
                    for c in cls_vals:
                        hist[c] = hist.get(c, 0) + 1
                    top = sorted(hist.items(), key=lambda kv: kv[1], reverse=True)[:10]
                    print(f"[DBG] vehicle det class hist (top10): {top}")
            detections_ = []
            for x1, y1, x2, y2, score, class_id in dets:
                if DEBUG_ALL_CLASSES or int(class_id) in vehicles:
                    detections_.append([x1, y1, x2, y2, score])

            # track vehicles
            track_ids = mot_tracker.update(np.asarray(detections_) if len(detections_) else np.empty((0, 5)))
            if DEBUG and frame_nmr < 10:
                print(f"[DBG] frame {frame_nmr}: filtered dets={len(detections_)}, tracks={len(track_ids)}")

            # optional: dump detections for debugging (include class id from raw dets)
            if DEBUG and frame_nmr == 0:
                with open('debug/test_detections.csv', 'w') as f:
                    f.write('type,frame,x1,y1,x2,y2,score,class_id_or_trackid\n')
                    for x1, y1, x2, y2, s, cid in dets:
                        f.write(f'vehicle_raw,{frame_nmr},{x1},{y1},{x2},{y2},{s},{int(cid)}\n')
                    for x1, y1, x2, y2, s in detections_:
                        f.write(f'vehicle_filtered,{frame_nmr},{x1},{y1},{x2},{y2},{s},-1\n')
            # detect license plates
            license_plates = license_plate_detector.predict(frame)
            if DEBUG and frame_nmr < 10:
                print(f"[DBG] frame {frame_nmr}: plate dets={len(license_plates)}")
            for x1, y1, x2, y2, score, class_id in license_plates:
                # assign license plate to car
                xcar1, ycar1, xcar2, ycar2, car_id = get_car((x1, y1, x2, y2, score, class_id), track_ids)

                if car_id != -1:
                    # crop license plate
                    lp_crop = frame[int(y1):int(y2), int(x1): int(x2), :]

                    # process license plate: try multiple binarization strategies
                    lp_crop_gray = cv2.cvtColor(lp_crop, cv2.COLOR_BGR2GRAY)
                    tries = []
                    tries.append(cv2.threshold(lp_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)[1])
                    tries.append(cv2.adaptiveThreshold(lp_crop_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 7))
                    tries.append(cv2.adaptiveThreshold(lp_crop_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3))

                    license_plate_text, license_plate_text_score = None, None
                    for cand in tries:
                        t, s = read_license_plate(cand)
                        if t is not None:
                            license_plate_text, license_plate_text_score = t, s
                            break

                    if license_plate_text is not None:
                        results[frame_nmr][car_id] = {
                            'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                            'license_plate': {
                                'bbox': [x1, y1, x2, y2],
                                'text': license_plate_text,
                                'bbox_score': score,
                                'text_score': license_plate_text_score
                            }
                        }
                        if DEBUG and frame_nmr < 10:
                            print(f"[DBG] frame {frame_nmr}: car {car_id} plate='{license_plate_text}' score={license_plate_text_score:.3f}")

        # save debug image with boxes for first few frames
            if DEBUG and frame_nmr < 10:
                dbg = frame.copy()
                # draw vehicle tracks
                for x1, y1, x2, y2, tid in (track_ids if len(track_ids) else []):
                    cv2.rectangle(dbg, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(dbg, f"ID{int(tid)}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                # draw raw vehicle dets (before filtering) in blue with class id
                for x1, y1, x2, y2, s, cid in (dets if len(dets) else []):
                    cv2.rectangle(dbg, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 1)
                    cv2.putText(dbg, f"{int(cid)}:{float(s):.2f}", (int(x1), max(12, int(y1) - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                # draw plate detections
                for x1, y1, x2, y2, score, _ in license_plates:
                    cv2.rectangle(dbg, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                    cv2.putText(dbg, f"{score:.2f}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imwrite(os.path.join('debug', f'frame_{frame_nmr:05d}.jpg'), dbg)

            # hint if filtering removes all vehicles
            if DEBUG and frame_nmr < 3 and len(dets) > 0 and len(detections_) == 0 and not DEBUG_ALL_CLASSES:
                print("[DBG] All vehicle detections were filtered out by VEHICLE_CLASSES. "
                      "Try: set DEBUG_ALL_CLASSES=1 or set VEHICLE_CLASSES=csv (e.g. 0,1,2,3,5,7).")

            # optional early stop for debugging speed
            if MAX_FRAMES and frame_nmr + 1 >= MAX_FRAMES:
                break

    cap.release()

    # Convert results to data list format
    print("Converting results to data list format...")
    data_list = results_to_data_list(results)
    
    # Perform interpolation
    print("Performing interpolation...")
    interpolated_data = interpolate_bounding_boxes(data_list)
    
    # 直接进行可视化处理，完全不生成CSV文件
    visualize_results(interpolated_data, video_path)
    
    print("处理和可视化完成！")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
# 這是基於 Python Flask、OpenVINO 和 OpenCV 的瑕疵偵測伺服器。
# 它接收從手機瀏覽器單次上傳的 JPEG 照片，進行推理，並在主頁上顯示結果。為了避免多個手機同時上傳導致推理衝突，伺服器端會對推理請求進行排隊處理。

import cv2
import numpy as np
import base64
import time
import qrcode
import socket
import threading
import os
from io import BytesIO
from flask import Flask, render_template_string, request, jsonify, url_for
from openvino.runtime import Core
from PIL import Image, ImageOps

# --- 配置參數 ---
MODEL_XML = "best_1280.xml"  
MODEL_BIN = "best_1280.bin"  
# MODEL_XML = "best.xml"  
# MODEL_BIN = "best.bin"  
DEVICE_NAME = "GPU"  # 預設使用 GPU
CONFIDENCE_THRESHOLD = 0.2
IOU_THRESHOLD = 0.4

# YOLOv8 模型參數
# INPUT_WIDTH = 640
# INPUT_HEIGHT = 640
INPUT_WIDTH = 1280
INPUT_HEIGHT = 1280
CLASS_NAMES = ['scratch'] # 替換為您的實際類別名稱

# --- Flask App 初始化 ---
STATIC_FOLDER = 'static'
os.makedirs(STATIC_FOLDER, exist_ok=True) # 確保靜態文件夾存在
app = Flask(__name__, static_folder=STATIC_FOLDER)


# --- 全域變數 ---
latest_original_path = None # 保存最新原始圖片的路徑
latest_processed_path = None # 保存最新結果圖片的路徑
latest_inference_time = 0 # 保存最新的推理時間
latest_detection_count = 0 # 保存最新的偵測數量
inference_lock = threading.Lock() # 確保 OpenVINO 推理的線程安全


def initialize_openvino(model_path):
    """初始化 OpenVINO 模型並編譯到指定的設備。"""
    global DEVICE_NAME
    try:
        ie = Core()
        print(f"可用的 OpenVINO 設備: {ie.available_devices}")
        model = ie.read_model(model=model_path)
        compiled_model = ie.compile_model(model=model, device_name=DEVICE_NAME)
        print(f"模型已成功編譯到 {DEVICE_NAME}。準備推理。")
        return compiled_model
    except Exception as e:
        print(f"OpenVINO 初始化失敗: {e}")
        print("切換至 CPU 模式...")
        try:
            ie = Core()
            model = ie.read_model(model=model_path)
            compiled_model = ie.compile_model(model=model, device_name="CPU")
            DEVICE_NAME = "CPU"
            print(f"模型已成功編譯到 CPU。")
            return compiled_model
        except Exception as e_cpu:
            print(f"CPU 備用模式啟動失敗: {e_cpu}")
            return None

def preprocess(frame, static_folder_path):
    """
    影像前處理：使用 letterboxing 調整大小以保持長寬比，
    然後轉換顏色、正規化。
    """
    # 目標尺寸
    target_h, target_w = INPUT_HEIGHT, INPUT_WIDTH
    
    # 原始尺寸
    h, w, _ = frame.shape
    
    # 計算縮放比例和新尺寸
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # 縮放影像
    resized_img = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # 創建一個灰色背景的畫布
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    
    # 計算貼上位置 (置中)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    
    # 將縮放後的影像貼到畫布上
    canvas[top:top + new_h, left:left + new_w] = resized_img
    
    # 轉換顏色並正規化
    img_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    # --- DEBUG: 儲存給模型的最終輸入影像 ---
    try:
        debug_img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(static_folder_path, 'debug_03_model_input.jpg'), debug_img_bgr)
    except Exception as e:
        print(f"DEBUG儲存失敗 (model_input): {e}")
    # --- END DEBUG ---

    input_tensor = np.transpose(img_rgb, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, 0).astype(np.float32) / 255.0
    
    return input_tensor

def postprocess(compiled_model, input_tensor, original_shape, device_name):
    """執行推理與後處理 (使用更穩健的YOLOv8輸出解析)。"""
    with inference_lock:
        inference_start = time.time()
        try:
            output_layer = compiled_model.output(0)
            result = compiled_model([input_tensor])[output_layer]
        except Exception as e:
            print(f"推理失敗或請求忙碌: {e}")
            return None, 0
    inference_time = (time.time() - inference_start) * 1000
    print(f"[{device_name}] 推理延遲: {inference_time:.2f} ms")

    predictions = np.squeeze(result).T

    boxes_data = predictions[:, :4]
    scores_data = predictions[:, 4:]

    max_scores = np.max(scores_data, axis=1)
    valid_indices = np.where(max_scores >= CONFIDENCE_THRESHOLD)[0]

    if len(valid_indices) == 0:
        return [], inference_time

    valid_boxes = boxes_data[valid_indices]
    valid_scores = max_scores[valid_indices]
    valid_class_ids = np.argmax(scores_data[valid_indices], axis=1)

    h_orig, w_orig = original_shape[:2]
    
    # 根據 letterbox 調整座標
    scale = min(INPUT_WIDTH / w_orig, INPUT_HEIGHT / h_orig)
    pad_x = (INPUT_WIDTH - w_orig * scale) / 2
    pad_y = (INPUT_HEIGHT - h_orig * scale) / 2

    # 中心點、寬度和高度
    cx = valid_boxes[:, 0]
    cy = valid_boxes[:, 1]
    w = valid_boxes[:, 2]
    h = valid_boxes[:, 3]

    # 從 letterbox 空間轉換回原始影像空間
    x1 = (cx - w / 2 - pad_x) / scale
    y1 = (cy - h / 2 - pad_y) / scale
    x2 = (cx + w / 2 - pad_x) / scale
    y2 = (cy + h / 2 - pad_y) / scale
    
    # 確保座標在影像範圍內
    x1 = np.maximum(0, x1)
    y1 = np.maximum(0, y1)
    x2 = np.minimum(w_orig, x2)
    y2 = np.minimum(h_orig, y2)

    # 計算轉換後的寬高
    widths = x2 - x1
    heights = y2 - y1
    
    # 組合用於 NMS 的 boxes
    nms_boxes_np = np.column_stack((x1, y1, widths, heights))
    nms_boxes = nms_boxes_np.astype(int).tolist()
    
    indices = cv2.dnn.NMSBoxes(nms_boxes, valid_scores.tolist(), CONFIDENCE_THRESHOLD, IOU_THRESHOLD)

    detections = []
    if len(indices) > 0:
        for i in indices.flatten():
            class_id = valid_class_ids[i]
            
            if 0 <= class_id < len(CLASS_NAMES):
                box = nms_boxes[i]
                score = valid_scores[i]
                class_name = CLASS_NAMES[class_id]
                detections.append((box, class_name, score))
            else:
                print(f"警告: 偵測到無效的類別 ID '{class_id}'。")
                
    return detections, inference_time

def draw_detections(frame, detections):
    """在影像上繪製偵測框。"""
    if not detections:
        return frame
    for box, name, score in detections:
        x, y, w, h = box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f"{name}: {score:.2f}"
        (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x, y - label_height - baseline), (x + label_width, y), (0, 255, 0), -1)
        cv2.putText(frame, label, (x, y - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame

# --- 模型初始化 ---
model = initialize_openvino(MODEL_XML)
if model is None:
    print("無法啟動 OpenVINO 核心，應用程式將退出。")
    exit(1)

# --- 網路設定 ---
def get_server_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

# SERVER_IP = get_server_ip()
# SERVER_IP = "192.168.137.1"
SERVER_PORT = 5000
# BASE_URL = f"http://{SERVER_IP}:{SERVER_PORT}"
BASE_URL = "https://dodgily-wiser-janeen.ngrok-free.dev"


# --- 路由與 Web 介面 ---
@app.route('/')
def index():
    """主控制台頁面：顯示結果和手機連接資訊。"""
    global DEVICE_NAME, latest_inference_time, latest_processed_path, latest_original_path
    
    qr_code_img = qrcode.make(BASE_URL + '/mobile_client')
    buffered = BytesIO()
    qr_code_img.save(buffered, format="PNG")
    qr_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

    # 為結果圖片URL添加時間戳以防止瀏覽器緩存
    original_image_url = None
    if latest_original_path:
        original_image_url = f"{url_for('static', filename=os.path.basename(latest_original_path))}?t={time.time()}"
        
    processed_image_url = None
    if latest_processed_path:
        processed_image_url = f"{url_for('static', filename=os.path.basename(latest_processed_path))}?t={time.time()}"

    html_template = """
    <!DOCTYPE html>
    <html lang="zh-TW">
    <head>
        <meta charset="UTF-8">
        <title>OpenVINO 瑕疵偵測控制台</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <style>
            .code-box { font-family: monospace; background: #2d3748; color: #a0aec0; padding: 10px; border-radius: 5px; }
            #drop-zone { border: 2px dashed #4a5568; border-radius: 10px; padding: 20px; text-align: center; transition: background-color 0.2s; }
            #drop-zone.dragover { background-color: #4a5568; }
        </style>
        <script>
            function uploadFile(file) {
                const formData = new FormData();
                formData.append('photo', file);
                
                fetch('/upload_desktop', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        updateImages(data.original_url, data.processed_url);
                        document.getElementById('inference-time').innerText = data.inference_time;
                        document.getElementById('detection-count').innerText = data.detections;
                    } else {
                        alert('上傳失敗: ' + data.error);
                    }
                })
                .catch(error => {
                    console.error('上傳錯誤:', error);
                    alert('網路傳輸失敗!');
                });
            }

            function updateImages(originalUrl, processedUrl) {
                const timestamp = new Date().getTime();
                const originalImg = document.getElementById('original-image');
                const processedImg = document.getElementById('processed-image');
                
                originalImg.src = originalUrl + '?t=' + timestamp;
                processedImg.src = processedUrl + '?t=' + timestamp;
            }

            setInterval(function() {
                fetch('/check_update')
                    .then(response => response.json())
                    .then(data => {
                        if (data.updated) {
                            updateImages(data.original_url, data.processed_url);
                            document.getElementById('inference-time').innerText = data.inference_time;
                            document.getElementById('detection-count').innerText = data.detection_count;
                        }
                    });
            }, 2000);

            window.onload = () => {
                const dropZone = document.getElementById('drop-zone');
                const fileInput = document.getElementById('file-input');
                const fileSelectBtn = document.getElementById('file-select-btn');

                dropZone.addEventListener('dragover', (e) => {
                    e.preventDefault();
                    dropZone.classList.add('dragover');
                });

                dropZone.addEventListener('dragleave', () => {
                    dropZone.classList.remove('dragover');
                });

                dropZone.addEventListener('drop', (e) => {
                    e.preventDefault();
                    dropZone.classList.remove('dragover');
                    const files = e.dataTransfer.files;
                    if (files.length > 0) {
                        uploadFile(files[0]);
                    }
                });
                
                fileSelectBtn.addEventListener('click', () => fileInput.click());

                fileInput.addEventListener('change', (e) => {
                    const files = e.target.files;
                    if (files.length > 0) {
                        uploadFile(files[0]);
                    }
                });
            };
        </script>
    </head>
    <body class="bg-gray-900 text-white p-6">
        <div class="max-w-7xl mx-auto">
            <h1 class="text-3xl font-bold mb-4 text-center">OpenVINO 伺服器狀態與偵測結果</h1>
            <p class="text-center text-sm mb-4 text-gray-400">
                推理設備 (Inference Device): <span class="font-bold text-green-400">{{ device }}</span> | 模型 (Model): YOLOv8 | 最後推理延遲 (Last Inference): <span id="inference-time">{{ inference_time }}</span> ms | 偵測數量 (Detections): <span id="detection-count">{{ detection_count }}</span>
            </p>
            
            <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <!-- Left Column: Controls -->
                <div class="lg:col-span-1 flex flex-col gap-6">
                    <!-- Mobile Connection -->
                    <div class="bg-gray-800 p-6 rounded-xl shadow-lg flex flex-col items-center">
                        <h2 class="text-xl font-semibold mb-3 border-b border-gray-700 w-full text-center pb-2">手機連線 (Mobile)</h2>
                        <p class="mb-4 text-sm text-gray-300">請用手機掃描 QR Code 或輸入網址</p>
                        <img src="data:image/png;base64,{{ qr_img | safe }}" alt="QR Code" class="w-48 h-48 mb-4 border-4 border-green-500 rounded-lg">
                        <div class="code-box w-full text-center break-all">{{ base_url }}/mobile_client</div>
                    </div>
                    
                    <!-- Desktop Upload -->
                    <div class="bg-gray-800 p-6 rounded-xl shadow-lg">
                        <h2 class="text-xl font-semibold mb-3 border-b border-gray-700 w-full text-center pb-2">桌面端上傳 (Desktop)</h2>
                        <div id="drop-zone">
                            <p class="text-gray-400">將圖片拖放到此處</p>
                            <p class="text-sm text-gray-500">或</p>
                            <button id="file-select-btn" class="bg-blue-600 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded mt-2">
                                選擇檔案
                            </button>
                            <input type="file" id="file-input" class="hidden" accept="image/jpeg, image/png">
                        </div>
                    </div>
                </div>

                <!-- Right Column: Image Results -->
                <div class="lg:col-span-2 bg-gray-800 p-4 rounded-xl shadow-lg">
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                        <div>
                            <h2 class="text-xl font-semibold mb-3 text-center">原始圖片 (Original)</h2>
                            <img id="original-image" src="{{ original_image_url if original_image_url else 'https://placehold.co/640x480/333/FFF?text=請上傳圖片...' }}" class="w-full rounded-lg shadow-md border-2 border-gray-600">
                        </div>
                        <div>
                            <h2 class="text-xl font-semibold mb-3 text-center">辨識結果 (Processed)</h2>
                            <img id="processed-image" src="{{ processed_image_url if processed_image_url else 'https://placehold.co/640x480/333/FFF?text=等待辨識結果...' }}" class="w-full rounded-lg shadow-md border-2 border-gray-600">
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    
    return render_template_string(
        html_template, 
        device=DEVICE_NAME,
        qr_img=qr_base64, 
        base_url=BASE_URL,
        original_image_url=original_image_url,
        processed_image_url=processed_image_url,
        inference_time=f"{latest_inference_time:.2f}",
        detection_count=latest_detection_count
    )

@app.route('/check_update')
def check_update():
    """提供給前端輪詢以檢查是否有新結果的 API。"""
    if latest_processed_path and latest_original_path:
        original_url = f"{url_for('static', filename=os.path.basename(latest_original_path))}"
        processed_url = f"{url_for('static', filename=os.path.basename(latest_processed_path))}"
        return jsonify({
            "updated": True, 
            "original_url": original_url,
            "processed_url": processed_url,
            "inference_time": f"{latest_inference_time:.2f}",
            "detection_count": latest_detection_count
        })
    return jsonify({"updated": False})


@app.route('/mobile_client')
def mobile_client():
    """手機端的相機拍照和上傳介面。"""
    html_template = """
    <!DOCTYPE html>
    <html lang="zh-TW">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>手機拍照上傳</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <style>
            .video-container { position: relative; width: 100vw; height: 100vh; }
            #videoElement { width: 100%; height: 100%; object-fit: cover; }
            #captureBtn {
                position: absolute; bottom: 30px; left: 50%; transform: translateX(-50%);
                width: 70px; height: 70px; border-radius: 50%; background-color: white;
                border: 5px solid #4a5568; cursor: pointer;
            }
        </style>
    </head>
    <body class="bg-gray-900 text-white flex justify-center items-center h-screen p-0 m-0 overflow-hidden">
        <div class="video-container">
            <video id="videoElement" autoplay playsinline></video>
            <div id="status" class="absolute top-0 left-0 right-0 p-3 bg-black bg-opacity-70 text-center text-sm z-10">等待相機權限...</div>
            <button id="captureBtn" title="拍照上傳"></button>
        </div>

        <script>
            const video = document.getElementById('videoElement');
            const statusDiv = document.getElementById('status');
            const captureBtn = document.getElementById('captureBtn');
            const canvas = document.createElement('canvas');
            const context = canvas.getContext('2d');
            const uploadUrl = '{{ base_url }}/upload_photo';

            async function startCamera() {
                if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                    statusDiv.textContent = '錯誤: 瀏覽器不支援相機 API';
                    return;
                }
                
                const constraints = { 
                    video: { 
                        facingMode: 'environment',
                        width: { ideal: 4096 },
                        height: { ideal: 2160 }
                    } 
                };

                try {
                    const stream = await navigator.mediaDevices.getUserMedia(constraints);
                    video.srcObject = stream;
                    video.onloadedmetadata = () => {
                        video.play();
                        canvas.width = video.videoWidth;
                        canvas.height = video.videoHeight;
                        statusDiv.textContent = '相機已就緒。點擊按鈕拍照。';
                    };
                } catch (err) {
                    console.error("相機存取錯誤:", err);
                    statusDiv.textContent = '相機存取被拒或無效: ' + err.name;
                }
            }

            captureBtn.addEventListener('click', () => {
                statusDiv.textContent = '正在擷取照片...';
                context.drawImage(video, 0, 0, canvas.width, canvas.height);
                
                const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
                statusDiv.textContent = '正在上傳照片...';

                fetch(uploadUrl, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ image: dataUrl })
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        statusDiv.textContent = `上傳成功！偵測到 ${data.detections} 個物件。`;
                    } else {
                        statusDiv.textContent = '上傳失敗: ' + data.error;
                    }
                })
                .catch(error => {
                    console.error('上傳錯誤:', error);
                    statusDiv.textContent = '網路傳輸失敗!';
                });
            });

            window.onload = startCamera;
        </script>
    </body>
    </html>
    """
    return render_template_string(html_template, base_url=BASE_URL)


def process_and_save_image(file_storage):
    """
    解碼、儲存、處理影像並回傳結果。
    此函數為 /upload_photo 和 /upload_desktop 的核心邏輯。
    """
    global latest_original_path, latest_processed_path, latest_inference_time, latest_detection_count
    
    # 根據用戶建議：先儲存為暫存檔案，再從檔案讀取
    temp_image_path = os.path.join(app.static_folder, 'temp_upload.jpg')
    try:
        file_storage.save(temp_image_path)
    except Exception as e:
        print(f"儲存暫存檔案失敗: {e}")
        return None, None, "儲存上傳檔案失敗"

    # 使用 Pillow 讀取影像並自動校正方向
    try:
        # 從檔案讀取，而不是從 stream
        image = Image.open(temp_image_path)
        image = ImageOps.exif_transpose(image) # 根據 EXIF 資訊校正方向
        
        # --- DEBUG: 儲存 EXIF 校正後的影像 ---
        try:
            image.save(os.path.join(app.static_folder, 'debug_01_exif_corrected.jpg'))
        except Exception as e:
            print(f"DEBUG儲存失敗 (exif_corrected): {e}")
        # --- END DEBUG ---

        # Pillow 色彩空間是 RGB，OpenCV 是 BGR，需要轉換
        # 如果影像是 RGBA，先轉換為 RGB
        if image.mode == 'RGBA':
            image = image.convert('RGB')
            
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # --- DEBUG: 儲存轉換為 OpenCV 格式後的影像 ---
        try:
            cv2.imwrite(os.path.join(app.static_folder, 'debug_02_opencv_frame.jpg'), frame)
        except Exception as e:
            print(f"DEBUG儲存失敗 (opencv_frame): {e}")
        # --- END DEBUG ---

    except Exception as e:
        print(f"使用 Pillow 解碼影像失敗: {e}")
        return None, None, "無法解碼或處理圖片"

    if frame is None:
        return None, None, "無法解碼圖片"

    # 儲存原始圖片
    original_save_path = os.path.join(app.static_folder, 'original_image.jpg')
    cv2.imwrite(original_save_path, frame)
    latest_original_path = original_save_path
    
    # 進行推理
    original_shape = frame.shape
    input_tensor = preprocess(frame.copy(), app.static_folder)
    detections, inference_time = postprocess(model, input_tensor, original_shape, DEVICE_NAME)
    
    if detections is None:
        latest_detection_count = 0 # 推理失敗時歸零
        return None, None, "推理失敗或請求忙碌"

    latest_inference_time = inference_time
    latest_detection_count = len(detections) # 更新偵測數量
    
    # 繪製偵測結果並儲存
    # 創建一個副本以在其上繪製，確保原始幀不會被修改
    frame_with_detections = frame.copy()
    draw_detections(frame_with_detections, detections)

    processed_save_path = os.path.join(app.static_folder, 'processed_image.jpg')
    cv2.imwrite(processed_save_path, frame_with_detections)
    latest_processed_path = processed_save_path

    print(f"原始圖片已儲存至: {original_save_path}")
    print(f"辨識結果已儲存至: {processed_save_path}")
    
    return detections, inference_time, None


@app.route('/upload_desktop', methods=['POST'])
def upload_desktop():
    """接收從桌面端上傳的照片。"""
    if 'photo' not in request.files:
        return jsonify({"success": False, "error": "No photo part"}), 400
    
    file = request.files['photo']
    detections, inference_time, error = process_and_save_image(file)

    if error:
        return jsonify({"success": False, "error": error}), 400
        
    return jsonify({
        "success": True, 
        "detections": len(detections),
        "inference_time": f"{inference_time:.2f}",
        "original_url": url_for('static', filename=os.path.basename(latest_original_path)),
        "processed_url": url_for('static', filename=os.path.basename(latest_processed_path))
    })


@app.route('/upload_photo', methods=['POST'])
def upload_photo():
    """接收手機上傳的 Base64 格式照片，進行推理並保存結果。"""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({"success": False, "error": "No image data in request"}), 400
        
        data_url = data['image']
        # 分割 data URL，取得 base64 編碼的資料部分
        header, encoded = data_url.split(",", 1)
        image_bytes = base64.b64decode(encoded)

    except Exception as e:
        print(f"解析 Base64 請求失敗: {e}")
        return jsonify({"success": False, "error": "Invalid Base64 image data"}), 400

    # 為了與 process_and_save_image 兼容，我們創建一個簡單的包裝器，
    # 它有一個 .save() 方法，就像 Flask 的 FileStorage 物件一樣。
    class BytesWrapper:
        def save(self, path):
            with open(path, 'wb') as f:
                f.write(self.data)
        
        def __init__(self, data):
            self.data = data

    file_wrapper = BytesWrapper(image_bytes)
    
    detections, _, error = process_and_save_image(file_wrapper)

    if error:
        return jsonify({"success": False, "error": error}), 400
    
    return jsonify({"success": True, "detections": len(detections)})


if __name__ == '__main__':
    print(f"--- 伺服器啟動 ---")
    print(f"請在筆電或本機瀏覽器開啟: {BASE_URL}")
    print(f"手機連線網址 (用於掃描): {BASE_URL}/mobile_client")
    
    # 使用 threaded=False 以避免與 OpenVINO 的線程競爭問題
    app.run(host='0.0.0.0', port=SERVER_PORT, debug=False, threaded=False)
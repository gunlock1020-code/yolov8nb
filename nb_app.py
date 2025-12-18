# -*- coding: utf-8 -*-
# 這是一個基於 Python、OpenVINO、OpenCV 和 Tkinter 的本地瑕疵偵測圖形介面應用程式。
# 它提供一個圖形介面，讓使用者可以選擇本地影像檔案，使用 YOLOv8 模型進行瑕疵偵測，
# 並在介面上顯示原始影像和偵測結果，同時將結果儲存到指定的子目錄中。

import cv2
import numpy as np
import time
import os
import sys
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
from openvino.runtime import Core

# --- 配置參數 ---
MODEL_XML = "best.xml"  
DEVICE_NAME = "GPU"  # 預設使用 GPU，如果失敗會自動切換到 CPU
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.4
OUTPUT_DIR = "yolo_results" # 儲存結果的子目錄

# YOLOv8 模型參數
INPUT_WIDTH = 640
INPUT_HEIGHT = 640
CLASS_NAMES = ['scratch'] # 替換為您的實際類別名稱

# --- OpenVINO 和影像處理函數 (與 CLI 版本相同) ---

def initialize_openvino(model_path, device_name):
    """初始化 OpenVINO 模型並編譯到指定的設備。"""
    try:
        ie = Core()
        print(f"可用的 OpenVINO 設備: {ie.available_devices}")
        if not os.path.exists(model_path):
            print(f"錯誤: 模型文件 '{model_path}' 不存在。")
            return None, device_name
        model = ie.read_model(model=model_path)
        compiled_model = ie.compile_model(model=model, device_name=device_name)
        print(f"模型已成功編譯到 {device_name}。")
        return compiled_model, device_name
    except Exception as e:
        print(f"在 {device_name} 上初始化 OpenVINO 失敗: {e}")
        if device_name == "GPU":
            print("嘗試切換至 CPU 模式...")
            try:
                ie = Core()
                model = ie.read_model(model=model_path)
                compiled_model = ie.compile_model(model=model, device_name="CPU")
                print("模型已成功編譯到 CPU。")
                return compiled_model, "CPU"
            except Exception as e_cpu:
                print(f"CPU 備用模式啟動失敗: {e_cpu}")
                return None, "CPU"
        else:
            return None, device_name

def preprocess(frame):
    """影像前處理。"""
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized_img = cv2.resize(img_rgb, (INPUT_WIDTH, INPUT_HEIGHT))
    input_tensor = np.transpose(resized_img, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, 0).astype(np.float32) / 255.0
    return input_tensor

def postprocess(compiled_model, input_tensor, original_shape, device_name):
    """執行推理與後處理 (使用更穩健的YOLOv8輸出解析)。"""
    inference_start = time.time()
    try:
        output_layer = compiled_model.output(0)
        result = compiled_model([input_tensor])[output_layer]
    except Exception as e:
        print(f"推理失敗: {e}")
        return None, 0
    inference_time = (time.time() - inference_start) * 1000
    print(f"[{device_name}] 推理延遲: {inference_time:.2f} ms")
    
    # YOLOv8 ONNX 模型通常輸出 (1, 84, 8400)，其中 84 = 4 (框) + 80 (類別)。
    # 我們需要將其轉置為 (1, 8400, 84) 來處理每個框。
    predictions = np.squeeze(result).T # -> (8400, 84)

    # --- 解析模型輸出 ---
    boxes_data = predictions[:, :4]
    scores_data = predictions[:, 4:]

    # 過濾掉置信度過低的框
    max_scores = np.max(scores_data, axis=1)
    valid_indices = np.where(max_scores >= CONFIDENCE_THRESHOLD)[0]

    if len(valid_indices) == 0:
        return [], inference_time # 如果沒有任何有效的框，直接返回

    # 提取有效的框、分數和類別ID
    valid_boxes = boxes_data[valid_indices]
    valid_scores = max_scores[valid_indices]
    valid_class_ids = np.argmax(scores_data[valid_indices], axis=1)

    # --- 座標轉換 ---
    # 將模型的 cx,cy,w,h 格式轉換為 x1,y1,x2,y2 格式，並縮放到原始影像尺寸
    h_orig, w_orig = original_shape
    
    cx = valid_boxes[:, 0]
    cy = valid_boxes[:, 1]
    w = valid_boxes[:, 2]
    h = valid_boxes[:, 3]

    x1 = (cx - w / 2) / INPUT_WIDTH * w_orig
    y1 = (cy - h / 2) / INPUT_HEIGHT * h_orig
    x2 = (cx + w / 2) / INPUT_WIDTH * w_orig
    y2 = (cy + h / 2) / INPUT_HEIGHT * h_orig
    
    # NMS 需要 (x, y, w, h) 格式的框
    # 將座標和尺寸組合成 NumPy 陣列，然後一次性轉換為整數列表，以避免 DeprecationWarning
    widths = x2 - x1
    heights = y2 - y1
    nms_boxes_np = np.column_stack((x1, y1, widths, heights))
    nms_boxes = nms_boxes_np.astype(int).tolist()
    
    # --- 執行 NMS ---
    indices = cv2.dnn.NMSBoxes(nms_boxes, valid_scores.tolist(), CONFIDENCE_THRESHOLD, IOU_THRESHOLD)

    detections = []
    if len(indices) > 0:
        for i in indices.flatten():
            class_id = valid_class_ids[i]
            
            # 再次檢查 class_id 是否有效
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

# --- GUI 應用程式 ---

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("YOLOv8 瑕疵偵測 (多檔案模式)")
        self.geometry("1300x700")

        # --- 資料存儲 ---
        self.processed_files = {} # 用於儲存原始路徑 -> 結果路徑的映射

        # --- 模型初始化 ---
        self.compiled_model, self.used_device = initialize_openvino(MODEL_XML, DEVICE_NAME)
        if self.compiled_model is None:
            self.destroy()
            sys.exit("模型初始化失敗，程式退出。")

        os.makedirs(OUTPUT_DIR, exist_ok=True)

        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # --- 介面佈局 ---
        # 頂部控制框架
        top_frame = ttk.Frame(self, padding=(10, 10, 10, 0))
        top_frame.grid(row=0, column=0, sticky="ew")
        top_frame.columnconfigure(1, weight=1)

        self.btn_select = ttk.Button(top_frame, text="選擇多個影像檔案", command=self.select_and_process_files)
        self.btn_select.grid(row=0, column=0, sticky="w")

        self.status_label = ttk.Label(top_frame, text="請選擇影像檔案進行偵測", anchor=tk.W)
        self.status_label.grid(row=0, column=1, sticky="ew", padx=10)
        
        # 主內容框架 (可調整左右窗格)
        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)

        # 左側: 檔案列表
        left_pane = ttk.Frame(main_pane, padding=5)
        ttk.Label(left_pane, text="檔案列表", font=("Helvetica", 12, "bold")).pack(anchor=tk.W)
        
        list_frame = ttk.Frame(left_pane)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.file_listbox = tk.Listbox(list_frame, height=10)
        self.file_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.file_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_listbox.config(yscrollcommand=scrollbar.set)
        self.file_listbox.bind("<<ListboxSelect>>", self.on_file_select)
        
        main_pane.add(left_pane, weight=1)

        # 右側: 影像顯示
        right_pane = ttk.Frame(main_pane, padding=5)
        right_pane.columnconfigure(0, weight=1)
        right_pane.columnconfigure(1, weight=1)
        right_pane.rowconfigure(1, weight=1)
        
        ttk.Label(right_pane, text="原始影像", font=("Helvetica", 12, "bold")).grid(row=0, column=0, pady=5)
        ttk.Label(right_pane, text="偵測結果", font=("Helvetica", 12, "bold")).grid(row=0, column=1, pady=5)
        
        self.orig_img_label = ttk.Label(right_pane, background="gray80", anchor=tk.CENTER)
        self.orig_img_label.grid(row=1, column=0, sticky="nsew", padx=5)

        self.result_img_label = ttk.Label(right_pane, background="gray80", anchor=tk.CENTER)
        self.result_img_label.grid(row=1, column=1, sticky="nsew", padx=5)

        main_pane.add(right_pane, weight=4)

    def select_and_process_files(self):
        file_paths = filedialog.askopenfilenames(
            title="選擇多個影像檔案",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_paths:
            return

        # 清理舊資料
        self.file_listbox.delete(0, tk.END)
        self.processed_files.clear()
        self.orig_img_label.config(image='')
        self.result_img_label.config(image='')

        total_files = len(file_paths)
        defect_count = 0
        processed_count = 0

        for idx, file_path in enumerate(file_paths):
            self.status_label.config(text=f"正在處理第 {idx+1}/{total_files} 個檔案: {os.path.basename(file_path)}...")
            self.update_idletasks()

            try:
                frame = cv2.imread(file_path)
                if frame is None:
                    print(f"警告: 無法讀取檔案 {file_path}")
                    continue
                
                processed_count += 1

                original_shape = frame.shape[:2]
                input_tensor = preprocess(frame.copy())
                detections, _ = postprocess(self.compiled_model, input_tensor, original_shape, self.used_device)
                result_frame = draw_detections(frame.copy(), detections)
                
                base_name, ext = os.path.splitext(os.path.basename(file_path))

                if detections:
                    defect_count += 1
                    output_filename = f"{base_name}_yolov8_defect{ext}"
                else:
                    output_filename = f"{base_name}_yolov8{ext}"

                output_path = os.path.join(OUTPUT_DIR, output_filename)
                cv2.imwrite(output_path, result_frame)
                
                # 儲存處理結果並更新列表
                self.processed_files[file_path] = output_path
                self.file_listbox.insert(tk.END, os.path.basename(file_path))

            except Exception as e:
                print(f"處理檔案 {file_path} 時發生錯誤: {e}")
        
        no_defect_count = processed_count - defect_count
        status_message = f"處理完成！全部 {processed_count} / 有瑕疵 {defect_count} / 無瑕疵 {no_defect_count}"
        self.status_label.config(text=status_message)

        # 自動選擇並顯示第一個檔案的結果
        if total_files > 0:
            self.file_listbox.selection_set(0)
            self.on_file_select(None)

    def on_file_select(self, event):
        selection_indices = self.file_listbox.curselection()
        if not selection_indices:
            return

        selected_index = selection_indices[0]
        selected_basename = self.file_listbox.get(selected_index)
        
        # 從 processed_files 中找到完整路徑
        orig_path = next((path for path in self.processed_files if os.path.basename(path) == selected_basename), None)
        if not orig_path:
            return

        result_path = self.processed_files[orig_path]

        try:
            # 顯示影像
            orig_frame = cv2.imread(orig_path)
            self.display_image(orig_frame, self.orig_img_label)
            
            result_frame = cv2.imread(result_path)
            self.display_image(result_frame, self.result_img_label)
            
            self.status_label.config(text=f"顯示結果: {selected_basename}")
        except Exception as e:
            self.status_label.config(text=f"顯示影像時發生錯誤: {e}")

    def display_image(self, cv2_image, label):
        """將 OpenCV 影像轉換並顯示在 Tkinter 標籤上。"""
        if cv2_image is None:
            label.config(image='')
            return

        img_rgb = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
        
        label_w, label_h = self.orig_img_label.winfo_width(), self.orig_img_label.winfo_height()
        if label_w < 2 or label_h < 2:
             label_w, label_h = 500, 500

        h, w, _ = img_rgb.shape
        scale = min(label_w / w, label_h / h)
        if scale < 1:
            w_new, h_new = int(w * scale), int(h * scale)
            img_resized = cv2.resize(img_rgb, (w_new, h_new), interpolation=cv2.INTER_AREA)
        else:
            img_resized = img_rgb

        img = Image.fromarray(img_resized)
        img_tk = ImageTk.PhotoImage(image=img)
        
        label.config(image=img_tk)
        label.image = img_tk

def main():
    """啟動 GUI 應用程式。"""
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()

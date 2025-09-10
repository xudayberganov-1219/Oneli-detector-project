import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import tempfile
import os
import cv2
import numpy as np
import time
import io
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import threading
import queue
import gc
import psutil
import datetime
import json
import base64

st.set_page_config(
    page_title="YOLOv8 Professional Detektor",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 50%, #667eea 100%);
        color: #ffffff;
    }
    
    .main-header {
        text-align: center;
        font-size: 3.5rem;
        font-weight: 900;
        margin: 1rem 0;
        background: linear-gradient(45deg, #ff6b6b, #4ecdc4, #45b7d1, #f9ca24);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-shadow: 0 0 30px rgba(255,255,255,0.5);
    }
    
    .sub-header {
        text-align: center;
        font-size: 1.3rem;
        color: #e8f4fd;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    .developer-badge {
        background: linear-gradient(45deg, #667eea, #764ba2);
        border-radius: 25px;
        padding: 0.5rem 1.5rem;
        margin: 0.5rem;
        display: inline-block;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    
    .metric-card {
        background: rgba(255, 255, 255, 0.15);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(15px);
    }
    
    .stButton > button {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 30px;
        font-weight: 700;
        transition: all 0.3s ease;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
        text-transform: uppercase;
    }
    
    .stButton > button:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 30px rgba(102, 126, 234, 0.5);
    }
    
    .status-active {
        background-color: #00ff88;
        animation: pulse 1.5s infinite;
    }
    
    .status-inactive {
        background-color: #ff4757;
    }
    
    @keyframes pulse {
        0% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.7; transform: scale(1.1); }
        100% { opacity: 1; transform: scale(1); }
    }
    
    .performance-meter {
        background: linear-gradient(90deg, #00ff88, #ffd700, #ff6b6b);
        height: 10px;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        font-size: 1rem;
        color: #b8c6db;
        border-top: 2px solid rgba(255,255,255,0.2);
        margin-top: 3rem;
        background: rgba(0,0,0,0.2);
        border-radius: 15px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>🎯 YOLOv8 PROFESSIONAL DETEKTOR</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Ilg'or AI Obyekt Aniqlash Tizimi - Real-vaqt Qayta Ishlash va Tahlil</p>", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("<div class='developer-badge'>👨‍💻 Dasturchi: Ilyosbek</div>", unsafe_allow_html=True)
with col2:
    st.markdown("<div class='developer-badge'>👨‍💻 Dasturchi: Jahongir</div>", unsafe_allow_html=True)

@st.cache_resource
def load_model(model_name="yolov8n.pt"):
    try:
        model = YOLO(model_name)
        return model
    except Exception as e:
        st.error(f"Model yuklashda xatolik: {e}")
        return None

@st.cache_data
def get_model_specs():
    return {
        "yolov8n.pt": {"size": "6.2MB", "speed": "Juda Tez", "accuracy": "Yaxshi", "fps": "120+"},
        "yolov8s.pt": {"size": "21.5MB", "speed": "Tez", "accuracy": "Yaxshiroq", "fps": "80+"},
        "yolov8m.pt": {"size": "49.7MB", "speed": "O'rtacha", "accuracy": "A'lo", "fps": "50+"},
        "yolov8l.pt": {"size": "83.7MB", "speed": "Sekin", "accuracy": "Mukammal", "fps": "30+"},
        "yolov8x.pt": {"size": "130.5MB", "speed": "Juda Sekin", "accuracy": "Eng Yaxshi", "fps": "15+"}
    }

def safe_file_cleanup(file_path, max_attempts=5):
    for attempt in range(max_attempts):
        try:
            if os.path.exists(file_path):
                time.sleep(0.1)
                gc.collect()
                os.remove(file_path)
                return True
        except (PermissionError, OSError):
            time.sleep(0.5)
    return False

def get_system_performance():
    cpu_percent = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()
    return {
        "cpu": cpu_percent,
        "memory": memory.percent,
        "available_memory": memory.available / (1024**3)
    }

def create_performance_chart(processing_times):
    if len(processing_times) > 1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=processing_times,
            mode='lines+markers',
            name='Qayta Ishlash Vaqti',
            line=dict(color='#00ff88', width=3),
            marker=dict(size=8)
        ))
        fig.update_layout(
            title="Real-vaqt Ishlash Monitori",
            xaxis_title="Kadr Raqami",
            yaxis_title="Qayta Ishlash Vaqti (ms)",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            height=300
        )
        return fig
    return None

def advanced_object_tracking(results_history):
    if len(results_history) < 2:
        return {}
    
    tracking_data = {}
    for frame_idx, results in enumerate(results_history[-10:]):
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
                
                obj_key = f"obj_{cls_id}_{frame_idx}"
                tracking_data[obj_key] = {
                    "class": cls_id,
                    "confidence": conf,
                    "center": center,
                    "frame": frame_idx
                }
    
    return tracking_data

def create_heatmap(detection_centers, image_shape):
    heatmap = np.zeros((image_shape[0] // 10, image_shape[1] // 10))
    for center in detection_centers:
        x, y = int(center[0] // 10), int(center[1] // 10)
        if 0 <= y < heatmap.shape[0] and 0 <= x < heatmap.shape[1]:
            heatmap[y, x] += 1
    return heatmap

def export_detection_report(all_detections, processing_times):
    report = {
        "vaqt_belgisi": datetime.datetime.now().isoformat(),
        "jami_aniqlashlar": len(all_detections),
        "noyob_sinflar": len(set(all_detections)),
        "o'rtacha_qayta_ishlash_vaqti": np.mean(processing_times) if processing_times else 0,
        "sinf_taqsimoti": dict(Counter(all_detections)),
        "ishlash_statistikasi": {
            "min_vaqt": min(processing_times) if processing_times else 0,
            "max_vaqt": max(processing_times) if processing_times else 0,
            "standart_og'ish": np.std(processing_times) if processing_times else 0
        }
    }
    return json.dumps(report, indent=2, ensure_ascii=False)

with st.sidebar:
    st.image("https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg", width=200)
    st.title("⚙️ ILGʻOR SOZLAMALAR")
    
    st.subheader("🤖 Model Konfiguratsiyasi")
    model_options = list(get_model_specs().keys())
    selected_model = st.selectbox("Modelni Tanlang", options=model_options, index=0)
    
    model_info = get_model_specs()[selected_model]
    st.success(f"📊 Hajmi: {model_info['size']}\n🚀 Tezlik: {model_info['speed']}\n🎯 Aniqlik: {model_info['accuracy']}\n⚡ FPS: {model_info['fps']}")
    
    st.subheader("🎛️ Aniqlash Parametrlari")
    conf_thresh = st.slider("Ishonchlilik Chegarasi", 0.1, 1.0, 0.5, 0.05)
    iou_thresh = st.slider("IoU Chegarasi", 0.1, 1.0, 0.45, 0.05)
    max_det = st.slider("Maksimal Obyektlar", 10, 1000, 300, 10)
    
    st.subheader("📂 Ish Rejimi")
    mode = st.radio("Rejimni Tanlang", [
        "🖼️ Rasm Tahlili",
        "🎥 Video Qayta Ishlash", 
        "📹 Jonli Kamera",
        "📁 Ommaviy Qayta Ishlash",
        "🔬 Ilg'or Tahlil",
        "🎮 Interaktiv Rejim"
    ])
    
    st.subheader("🎨 Vizual Sozlamalar")
    show_labels = st.checkbox("Yorliqlarni Ko'rsatish", True)
    show_conf = st.checkbox("Ishonchlilikni Ko'rsatish", True)
    show_heatmap = st.checkbox("Issiqlik Xaritasini Ko'rsatish", False)
    line_thickness = st.slider("Chiziq Qalinligi", 1, 10, 3)
    
    st.subheader("📊 Ishlash Monitori")
    perf = get_system_performance()
    st.metric("CPU Foydalanish", f"{perf['cpu']:.1f}%")
    st.metric("Xotira Foydalanish", f"{perf['memory']:.1f}%")
    st.metric("Mavjud RAM", f"{perf['available_memory']:.1f} GB")

model = load_model(selected_model)
if model is None:
    st.stop()

def create_enhanced_visualization(image, results, show_labels=True, show_conf=True, thickness=3):
    if not results or len(results[0].boxes) == 0:
        return image
    
    img_array = np.array(image)
    detection_centers = []
    
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        detection_centers.append(center)
        
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)
        ]
        color = colors[cls_id % len(colors)]
        
        cv2.rectangle(img_array, (x1, y1), (x2, y2), color, thickness)
        
        if show_labels or show_conf:
            label = model.names[cls_id] if show_labels else ""
            conf_text = f"{conf:.2f}" if show_conf else ""
            text = f"{label} {conf_text}".strip()
            
            if text:
                font_scale = 0.7
                font_thickness = 2
                (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
                
                cv2.rectangle(img_array, (x1, y1 - text_height - 10), (x1 + text_width + 10, y1), color, -1)
                cv2.putText(img_array, text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
        
        cv2.circle(img_array, center, 5, color, -1)
    
    return Image.fromarray(img_array), detection_centers

def process_image_professional(image_pil, conf_threshold, iou_threshold, max_detections):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            image_pil.save(temp_file.name, format="JPEG")
            temp_path = temp_file.name
        
        start_time = time.time()
        results = model.predict(
            source=temp_path,
            conf=conf_threshold,
            iou=iou_threshold,
            max_det=max_detections,
            verbose=False
        )
        processing_time = (time.time() - start_time) * 1000
        
        annotated_img, detection_centers = create_enhanced_visualization(
            image_pil, results, show_labels, show_conf, line_thickness
        )
        
        detected_objects = []
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                conf = float(box.conf[0])
                detected_objects.append({"yorliq": label, "ishonchlilik": conf})
        
        safe_file_cleanup(temp_path)
        
        return annotated_img, detected_objects, processing_time, detection_centers
        
    except Exception as e:
        st.error(f"Qayta ishlashda xatolik: {e}")
        return None, [], 0, []

def process_video_professional(video_path, conf_threshold, iou_threshold, max_detections):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Video faylini ochib bo'lmadi")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    col1, col2, col3, col4 = st.columns(4)
    video_placeholder = st.empty()
    progress_bar = st.progress(0)
    
    frame_count = 0
    total_objects = 0
    all_detections = []
    processing_times = []
    results_history = []
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            progress = frame_count / total_frames if total_frames > 0 else 0
            progress_bar.progress(min(progress, 1.0))
            
            start_time = time.time()
            results = model.predict(
                source=frame,
                conf=conf_threshold,
                iou=iou_threshold,
                max_det=max_detections,
                verbose=False
            )
            proc_time = (time.time() - start_time) * 1000
            processing_times.append(proc_time)
            results_history.append(results)
            
            annotated_frame = results[0].plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            if len(results[0].boxes) > 0:
                labels = [model.names[int(cls)] for cls in results[0].boxes.cls]
                all_detections.extend(labels)
                total_objects += len(labels)
            
            video_placeholder.image(annotated_frame, channels="RGB", use_column_width=True)
            
            current_fps = 1000 / proc_time if proc_time > 0 else 0
            current_objects = len(results[0].boxes) if results[0].boxes is not None else 0
            
            with col1:
                st.metric("Kadr", f"{frame_count}/{total_frames}")
            with col2:
                st.metric("FPS", f"{current_fps:.1f}")
            with col3:
                st.metric("Obyektlar", current_objects)
            with col4:
                st.metric("Jami Topilgan", total_objects)
            
            time.sleep(max(0, (1/fps) - (proc_time/1000)))
    
    except Exception as e:
        st.error(f"Video qayta ishlashda xatolik: {e}")
    finally:
        cap.release()
        
        if all_detections:
            st.subheader("📊 Video Tahlili Tugallandi")
            
            final_stats = Counter(all_detections)
            
            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(
                    x=list(final_stats.keys()),
                    y=list(final_stats.values()),
                    title="Aniqlangan Obyektlar Statistikasi"
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                perf_chart = create_performance_chart(processing_times)
                if perf_chart:
                    st.plotly_chart(perf_chart, use_container_width=True)
            
            report = export_detection_report(all_detections, processing_times)
            st.download_button(
                "📊 Tahlil Hisobotini Yuklab Olish",
                data=report,
                file_name=f"video_tahlil_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )

def live_camera_processing():
    st.subheader("📹 Jonli Kamera Qayta Ishlash")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        camera_source = st.selectbox("Kamera Manbai", [0, 1, 2])
    with col2:
        resolution = st.selectbox("Ruxsat", ["640x480", "1280x720", "1920x1080"])
    with col3:
        record_session = st.checkbox("Seansni Yozib Olish")
    
    start_camera = st.button("🎬 Kamerani Boshlash", type="primary")
    stop_camera = st.button("⏹️ To'xtatish")
    
    if start_camera:
        cap = cv2.VideoCapture(camera_source)
        
        if not cap.isOpened():
            st.error("Kameraga kirish imkoni yo'q")
            return
        
        width, height = map(int, resolution.split('x'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        video_placeholder = st.empty()
        col1, col2, col3, col4 = st.columns(4)
        
        fps_display = col1.empty()
        objects_display = col2.empty()
        status_display = col3.empty()
        time_display = col4.empty()
        
        frame_count = 0
        start_time = time.time()
        session_detections = []
        processing_times = []
        
        recorded_frames = [] if record_session else None
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                current_time = time.time()
                elapsed_time = current_time - start_time
                fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                
                proc_start = time.time()
                results = model.predict(
                    source=frame,
                    conf=conf_thresh,
                    iou=iou_thresh,
                    max_det=max_det,
                    verbose=False
                )
                proc_time = (time.time() - proc_start) * 1000
                processing_times.append(proc_time)
                
                annotated_frame = results[0].plot()
                annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                
                if record_session and recorded_frames is not None:
                    recorded_frames.append(annotated_frame)
                
                video_placeholder.image(annotated_frame, channels="RGB", use_column_width=True)
                
                num_objects = len(results[0].boxes) if results[0].boxes is not None else 0
                if num_objects > 0:
                    labels = [model.names[int(cls)] for cls in results[0].boxes.cls]
                    session_detections.extend(labels)
                
                fps_display.metric("FPS", f"{fps:.1f}")
                objects_display.metric("Obyektlar", num_objects)
                status_display.markdown("🟢 **JONLI**")
                time_display.metric("Vaqt", f"{elapsed_time:.1f}s")
                
                if stop_camera:
                    break
                    
        except Exception as e:
            st.error(f"Kamera xatoligi: {e}")
        finally:
            cap.release()
            status_display.markdown("🔴 **TO'XTATILDI**")
            
            if session_detections:
                st.subheader("📊 Seans Xulosasi")
                session_stats = Counter(session_detections)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Jami Aniqlangan Obyektlar", len(session_detections))
                    st.metric("Noyob Sinflar", len(session_stats))
                    st.metric("O'rtacha FPS", f"{fps:.1f}")
                
                with col2:
                    fig = px.pie(
                        values=list(session_stats.values()),
                        names=list(session_stats.keys()),
                        title="Aniqlash Taqsimoti"
                    )
                    fig.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='white'
                    )
                    st.plotly_chart(fig, use_container_width=True)

def batch_processing_advanced():
    st.subheader("📁 Ilg'or Ommaviy Qayta Ishlash")
    
    uploaded_files = st.file_uploader(
        "Bir Nechta Fayl Yuklang",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.info(f"📊 {len(uploaded_files)} ta fayl yuklandi")
        
        col1, col2 = st.columns(2)
        with col1:
            parallel_processing = st.checkbox("Parallel Qayta Ishlash", True)
        with col2:
            export_results = st.checkbox("Batafsil Natijalarni Eksport Qilish", False)
        
        if st.button("🚀 Ommaviy Qayta Ishlashni Boshlash", type="primary"):
            progress_bar = st.progress(0)
            results_container = st.container()
            
            batch_results = []
            total_processing_time = 0
            
            for i, file in enumerate(uploaded_files):
                progress = (i + 1) / len(uploaded_files)
                progress_bar.progress(progress)
                
                with results_container:
                    st.markdown(f"### 📄 Qayta ishlanmoqda: {file.name}")
                    
                    if file.type.startswith('image'):
                        image = Image.open(file).convert("RGB")
                        annotated_img, detected_objects, proc_time, centers = process_image_professional(
                            image, conf_thresh, iou_thresh, max_det
                        )
                        
                        total_processing_time += proc_time
                        
                        if annotated_img:
                            col1, col2 = st.columns(2)
                            with col1:
                                st.image(image, caption="Asl Nusxa", use_column_width=True)
                            with col2:
                                st.image(annotated_img, caption="Qayta Ishlangan", use_column_width=True)
                            
                            if detected_objects:
                                df = pd.DataFrame(detected_objects)
                                st.dataframe(df, use_container_width=True)
                                
                                batch_results.append({
                                    'fayl_nomi': file.name,
                                    'obyektlar_soni': len(detected_objects),
                                    'qayta_ishlash_vaqti_ms': proc_time,
                                    'aniqlashlar': detected_objects
                                })
                    
                    st.markdown("---")
            
            if batch_results:
                st.subheader("📊 Ommaviy Qayta Ishlash Xulosasi")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Qayta Ishlangan Fayllar", len(batch_results))
                with col2:
                    total_objects = sum(r['obyektlar_soni'] for r in batch_results)
                    st.metric("Jami Obyektlar", total_objects)
                with col3:
                    st.metric("Jami Vaqt", f"{total_processing_time:.0f}ms")
                with col4:
                    avg_time = total_processing_time / len(batch_results)
                    st.metric("O'rtacha Vaqt/Fayl", f"{avg_time:.0f}ms")
                
                batch_df = pd.DataFrame([
                    {
                        'Fayl': r['fayl_nomi'],
                        'Obyektlar': r['obyektlar_soni'],
                        'Vaqt (ms)': r['qayta_ishlash_vaqti_ms']
                    } for r in batch_results
                ])
                st.dataframe(batch_df, use_container_width=True)
                
                if export_results:
                    detailed_report = {
                        'ommaviy_xulosa': {
                            'jami_fayllar': len(batch_results),
                            'jami_obyektlar': total_objects,
                            'jami_qayta_ishlash_vaqti_ms': total_processing_time,
                            'vaqt_belgisi': datetime.datetime.now().isoformat()
                        },
                        'fayl_natijalari': batch_results
                    }
                    
                    st.download_button(
                        "📊 Ommaviy Hisobotni Yuklab Olish",
                        data=json.dumps(detailed_report, indent=2, ensure_ascii=False),
                        file_name=f"ommaviy_hisobot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )

def advanced_analytics_mode():
    st.subheader("🔬 Ilg'or Tahlil Rejimi")
    
    uploaded_file = st.file_uploader("Chuqur tahlil uchun fayl yuklang", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Asl Rasm", use_column_width=True)
        
        with col2:
            with st.spinner("Chuqur tahlil amalga oshirilmoqda..."):
                annotated_img, detected_objects, proc_time, centers = process_image_professional(
                    image, conf_thresh, iou_thresh, max_det
                )
            
            if annotated_img:
                st.image(annotated_img, caption="Tahlil Natijasi", use_column_width=True)
        
        if detected_objects:
            st.subheader("📊 Batafsil Tahlil")
            
            df = pd.DataFrame(detected_objects)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### Obyekt Taqsimoti")
                class_counts = df['yorliq'].value_counts()
                fig = px.pie(values=class_counts.values, names=class_counts.index)
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Ishonchlilik Tahlili")
                fig = px.histogram(df, x='ishonchlilik', nbins=20)
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col3:
                st.markdown("#### Aniqlash Issiqlik Xaritasi")
                if show_heatmap and centers:
                    heatmap = create_heatmap(centers, image.size)
                    fig = px.imshow(heatmap, color_continuous_scale='hot')
                    fig.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='white'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("#### Batafsil Aniqlash Jadvali")
            enhanced_df = df.copy()
            enhanced_df['ishonchlilik_foizi'] = (enhanced_df['ishonchlilik'] * 100).round(2)
            enhanced_df['aniqlash_id'] = range(1, len(enhanced_df) + 1)
            st.dataframe(enhanced_df, use_container_width=True)

def interactive_mode():
    st.subheader("🎮 Interaktiv Aniqlash Rejimi")
    
    uploaded_file = st.file_uploader("Interaktiv tahlil uchun rasm yuklang", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        
        st.markdown("#### Real-vaqt Parametr Sozlash")
        
        col1, col2 = st.columns(2)
        
        with col1:
            interactive_conf = st.slider("Interaktiv Ishonchlilik", 0.1, 1.0, 0.5, 0.01, key="interactive_conf")
            interactive_iou = st.slider("Interaktiv IoU", 0.1, 1.0, 0.45, 0.01, key="interactive_iou")
        
        with col2:
            interactive_max_det = st.slider("Interaktiv Maksimal Aniqlashlar", 10, 500, 100, 5, key="interactive_max_det")
            update_realtime = st.checkbox("Real-vaqt Yangilanishlar", True)
        
        if update_realtime:
            with st.spinner("Yangi parametrlar bilan qayta ishlanmoqda..."):
                annotated_img, detected_objects, proc_time, centers = process_image_professional(
                    image, interactive_conf, interactive_iou, interactive_max_det
                )
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Asl Nusxa", use_column_width=True)
            with col2:
                if annotated_img:
                    st.image(annotated_img, caption="Interaktiv Natija", use_column_width=True)
            
            if detected_objects:
                st.markdown(f"**{len(detected_objects)} ta obyekt {proc_time:.1f}ms da aniqlandi**")
                
                interactive_df = pd.DataFrame(detected_objects)
                st.dataframe(interactive_df, use_container_width=True)

if mode == "🖼️ Rasm Tahlili":
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    st.subheader("🖼️ Professional Rasm Tahlili")
    
    uploaded_file = st.file_uploader("Rasm Yuklang", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        with st.spinner("Rasm yuklanmoqda..."):
            image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📷 Asl Rasm")
            st.image(image, use_column_width=True)
            st.info(f"📐 O'lchamlar: {image.size[0]}x{image.size[1]}")
        
        with col2:
            st.markdown("#### 🤖 AI Tahlil Natijasi")
            
            with st.spinner("AI qayta ishlash jarayoni..."):
                annotated_img, detected_objects, proc_time, centers = process_image_professional(
                    image, conf_thresh, iou_thresh, max_det
                )
            
            if annotated_img:
                st.image(annotated_img, use_column_width=True)
                st.success(f"⚡ Qayta ishlash {proc_time:.1f}ms da tugallandi")
        
        if detected_objects:
            st.markdown("### 📊 Aniqlash Tahlili")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Topilgan Obyektlar", len(detected_objects))
            with col2:
                unique_classes = len(set(obj['yorliq'] for obj in detected_objects))
                st.metric("Noyob Sinflar", unique_classes)
            with col3:
                avg_conf = np.mean([obj['ishonchlilik'] for obj in detected_objects])
                st.metric("O'rtacha Ishonchlilik", f"{avg_conf:.2%}")
            
            df = pd.DataFrame(detected_objects)
            st.dataframe(df, use_container_width=True)
            
            class_counts = Counter(obj['yorliq'] for obj in detected_objects)
            if len(class_counts) > 1:
                fig = px.bar(
                    x=list(class_counts.keys()),
                    y=list(class_counts.values()),
                    title="Obyekt Sinfi Taqsimoti"
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            img_buffer = io.BytesIO()
            annotated_img.save(img_buffer, format="JPEG")
            img_bytes = img_buffer.getvalue()
            
            st.download_button(
                "💾 Natijani Yuklab Olish",
                data=img_bytes,
                file_name=f"aniqlangan_{uploaded_file.name}",
                mime="image/jpeg"
            )
        else:
            st.warning("⚠️ Hech qanday obyekt aniqlanmadi. Ishonchlilik chegarasini sozlang.")
    
    st.markdown("</div>", unsafe_allow_html=True)

elif mode == "🎥 Video Qayta Ishlash":
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    st.subheader("🎥 Professional Video Qayta Ishlash")
    
    uploaded_video = st.file_uploader("Video Yuklang", type=["mp4", "avi", "mov"])
    
    if uploaded_video is not None:
        with st.spinner("Video yuklanmoqda..."):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            tfile.close()
            video_path = tfile.name
        
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        
        st.info(f"📊 Video Ma'lumoti: {fps} FPS, {frame_count} kadr, {duration:.1f} soniya")
        
        if st.button("▶️ Video Qayta Ishlashni Boshlash", type="primary"):
            process_video_professional(video_path, conf_thresh, iou_thresh, max_det)
        
        safe_file_cleanup(video_path)
    
    st.markdown("</div>", unsafe_allow_html=True)

elif mode == "📹 Jonli Kamera":
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    live_camera_processing()
    st.markdown("</div>", unsafe_allow_html=True)

elif mode == "📁 Ommaviy Qayta Ishlash":
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    batch_processing_advanced()
    st.markdown("</div>", unsafe_allow_html=True)

elif mode == "🔬 Ilg'or Tahlil":
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    advanced_analytics_mode()
    st.markdown("</div>", unsafe_allow_html=True)

elif mode == "🎮 Interaktiv Rejim":
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    interactive_mode()
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    <h3>🚀 YOLOv8 PROFESSIONAL DETEKTOR</h3>
    <p><strong>Dasturchilar:</strong> 👨‍💻 Ilyosbek va 👨‍💻 Jahongir</p>
    <p>🎯 Ilg'or AI Obyekt Aniqlash Tizimi | 📧 Aloqa: ai.dasturchilar@tech.uz</p>
    <p>⚡ Real-vaqt Qayta Ishlash | 📊 Ilg'or Tahlil | 🔬 Professional Daraja</p>
</div>
""", unsafe_allow_html=True)

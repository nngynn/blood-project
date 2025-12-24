import streamlit as st
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
import numpy as np
import cv2
import pandas as pd
from PIL import Image
import torch
import os

# --- 1. CẤU HÌNH GIAO DIỆN ---
st.set_page_config(page_title="Leukemia AI Diagnosis", page_icon="🩸", layout="wide")
st.markdown("""
<style>
    .stButton>button {background-color: #bd1e1e; color: white; font-weight: bold; border-radius: 5px; height: 3em;}
    h1 {color: #bd1e1e;}
    .stAlert {display: none;} /* Ẩn cảnh báo rác */
    
    /* Style cho Card Chẩn đoán */
    .diagnosis-box {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
        color: white;
        font-weight: bold;
    }
    .safe {background-color: #28a745;}
    .warning {background-color: #ffc107; color: black;}
    .danger {background-color: #dc3545;}
</style>
""", unsafe_allow_html=True)

# --- 2. LOAD MODELS ---
@st.cache_resource
def load_models():
    yolo = YOLO('best.pt') 
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam_checkpoint = "sam_vit_h_4b8939.pth" # Model SAM Huge (2.4GB)
    
    if not os.path.exists(sam_checkpoint):
        st.error(f"⚠️ LỖI: Thiếu file '{sam_checkpoint}'.")
        st.stop()
        
    model_type = "vit_h"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    
    return yolo, predictor

try:
    with st.spinner("🏥 Đang khởi động hệ thống chẩn đoán..."):
        yolo_model, sam_predictor = load_models()
except Exception as e:
    st.error(f"Lỗi: {e}")
    st.stop()

# --- 3. LOGIC PHÂN TÍCH (X-RAY & N:C) ---
def analyze_cell_precision(image_rgb, mask_bool):
    try:
        mask_uint8 = mask_bool.astype(np.uint8) * 255
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        
        # Lấy pixel thuộc tế bào
        cell_pixels = gray[mask_bool]
        if len(cell_pixels) == 0: return 0, 0, None
        
        # Otsu tách nhân
        otsu_thresh, _ = cv2.threshold(cell_pixels, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        nucleus_mask = (gray < otsu_thresh) & mask_bool
        
        # Tính toán
        area_nucleus = np.count_nonzero(nucleus_mask)
        area_cell = np.count_nonzero(mask_bool)
        nc_ratio = area_nucleus / area_cell if area_cell > 0 else 0
        
        # Độ mịn
        nucleus_values = gray[nucleus_mask]
        texture_std = np.std(nucleus_values) if len(nucleus_values) > 10 else 0
            
        return nc_ratio, texture_std, nucleus_mask
    except:
        return 0, 0, None

# --- 4. GIAO DIỆN TRÁI (ĐIỀU KHIỂN) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3022/3022349.png", width=80)
    st.title("⚙️ Bảng Điều Khiển")
    
    st.subheader("1. Chế độ Hiển thị")
    xray_mode = st.toggle("🩺 Bật X-Ray (Soi Nhân)", value=False)
    
    st.subheader("2. Tinh chỉnh AI")
    conf = st.slider("Độ nhạy (Confidence)", 0.0, 1.0, 0.30, 0.05, help="Mức 0.30 giúp loại bỏ hồng cầu nhiễu.")
    
    st.subheader("3. Tiêu chí Blast (Ung thư)")
    nc_limit = st.slider("Ngưỡng N:C Ratio >", 0.5, 0.95, 0.65)
    tex_limit = st.slider("Độ Mịn <", 5.0, 50.0, 25.0)

# --- 5. GIAO DIỆN CHÍNH ---
st.title("🩸 Leukemia AI Diagnosis System")
st.caption("Hệ thống chẩn đoán hỗ trợ bác sĩ dựa trên tiêu chuẩn WHO (Blast > 20%).")

uploaded_file = st.file_uploader("Tải ảnh tiêu bản máu...", type=['jpg', 'png', 'jpeg'])

if uploaded_file:
    image_pil = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image_pil)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🔬 Hình ảnh Vi thể")
        status = st.status("⏳ Đang phân tích tổng thể...", expanded=True)
        
        results = yolo_model(image_pil, conf=conf)
        sam_predictor.set_image(image_np)
        
        detections = []
        final_vis = image_np.copy()
        overlay = np.zeros_like(image_np)
        
        boxes = results[0].boxes
        if len(boxes) > 0:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # SAM Segment
                input_box = np.array([x1, y1, x2, y2])
                masks, _, _ = sam_predictor.predict(box=input_box[None, :], multimask_output=False)
                best_mask = masks[0]
                
                # Phân tích Y khoa
                nc, tex, nuc_mask = analyze_cell_precision(image_np, best_mask)
                
                # Đánh giá Rủi ro
                is_blast = (nc > nc_limit) and (tex < tex_limit if tex > 0 else False)
                risk_level = "BLAST (Ác tính)" if is_blast else "Lành tính"
                color = (255, 0, 0) if is_blast else (0, 255, 0)
                
                # Vẽ hình
                if xray_mode: # Chế độ X-Ray
                    if nuc_mask is not None:
                        contours, _ = cv2.findContours(nuc_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(final_vis, contours, -1, (0, 255, 255), 2) # Viền Cyan
                    cv2.rectangle(final_vis, (x1, y1), (x2, y2), color, 1)
                else: # Chế độ thường
                    overlay[best_mask] = color
                    cv2.rectangle(final_vis, (x1, y1), (x2, y2), color, 2)

                # Label
                label = f"{nc:.2f}"
                cv2.putText(final_vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                detections.append({
                    "ID": i+1,
                    "N:C Ratio": nc,
                    "Độ mịn": tex,
                    "Kết quả": risk_level
                })
            
            status.update(label="✅ Hoàn tất!", state="complete", expanded=False)
        
        # Hiển thị ảnh
        alpha = 0.35 if not xray_mode else 0
        final_img = cv2.addWeighted(final_vis, 1.0, overlay, alpha, 0)
        st.image(final_img, use_container_width=True, channels="RGB")

    with col2:
        st.subheader("📊 KẾT QUẢ CHẨN ĐOÁN")
        
        if detections:
            df = pd.DataFrame(detections)
            
            # --- TÍNH TOÁN TỶ LỆ BỆNH (QUAN TRỌNG) ---
            total_cells = len(df)
            blast_count = len(df[df['Kết quả'] == 'BLAST (Ác tính)'])
            blast_ratio = (blast_count / total_cells) * 100 if total_cells > 0 else 0
            
            # --- CARD CHẨN ĐOÁN MÀU SẮC ---
            if blast_ratio >= 20:
                diagnosis_text = f"NGUY CƠ CAO (ALL)<br>Tỷ lệ Blast: {blast_ratio:.1f}% (>20%)"
                css_class = "danger"
                advice = "⚠️ CẢNH BÁO Y KHOA: Tỷ lệ tế bào non vượt ngưỡng chẩn đoán Bạch cầu cấp. Đề nghị làm tủy đồ ngay lập tức."
            elif blast_ratio >= 5:
                diagnosis_text = f"NGHI NGỜ / THEO DÕI<br>Tỷ lệ Blast: {blast_ratio:.1f}%"
                css_class = "warning"
                advice = "⚠️ Cảnh báo: Số lượng tế bào non tăng cao bất thường. Cần hội chẩn chuyên khoa."
            else:
                diagnosis_text = f"BÌNH THƯỜNG<br>Tỷ lệ Blast: {blast_ratio:.1f}% (<5%)"
                css_class = "safe"
                advice = "✅ Kết luận: Hình thái tế bào ngoại vi trong giới hạn bình thường."

            # Hiển thị Card màu
            st.markdown(f'<div class="diagnosis-box {css_class}">{diagnosis_text}</div>', unsafe_allow_html=True)
            st.info(advice)
            
            # Thanh tiến trình (Progress Bar) mô phỏng mức độ nghiêm trọng
            st.write("**Thang đo mức độ nghiêm trọng:**")
            st.progress(min(blast_ratio / 100, 1.0))
            
            # Bảng chi tiết
            st.markdown("---")
            st.write("**Chi tiết từng tế bào:**")
            
            def highlight(val):
                return 'color: red; font-weight: bold' if 'BLAST' in val else 'color: green'
            
            st.dataframe(df.style.applymap(highlight, subset=['Kết quả']), use_container_width=True, height=400)
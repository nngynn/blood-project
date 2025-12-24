tải thêm file này vô rồi sao chép vô thư mục: https://drive.google.com/file/d/1J9Mo83zvaSN0ZTxMJrxvFe1nUutVlzch/view?usp=sharing
https://drive.google.com/file/d/1ethnpFm7huaFmBCl6zAd8KpGsvZHIym-/view?usp=sharing
Sau khi tải xong, hãy chép (copy) file đó vào nằm chung thư mục với app.py. Cấu trúc thư mục phải trông y hệt như thế này:
Thư mục chứa phần mềm/
│
├── app.py                 <-- File Code
├── best.pt                <-- Model YOLO
└── sam_vit_h_4b8939.pth   <-- Model SAM (Vừa tải về)
và best.pt
🛠️ BƯỚC 1: CHUẨN BỊ FILE (RẤT QUAN TRỌNG)
Để phần mềm chạy được, bạn cần đảm bảo trong thư mục máy tính của bạn có đủ 3 file sau đây. Nếu thiếu 1 file, phần mềm sẽ báo lỗi ngay.

app.py: File mã nguồn (Code) chính.

best.pt: File trí tuệ nhân tạo YOLO (Bạn đã có).

sam_vit_h_4b8939.pth: File trí tuệ nhân tạo SAM (Cắt lớp tế bào).
Đây là nội dung file README.md được viết chuyên biệt cho người không rành về công nghệ. Bạn chỉ cần copy toàn bộ nội dung bên dưới, tạo một file tên là README.md (hoặc Huong_Dan_Su_Dung.txt) và lưu vào cùng thư mục dự án.

Tôi đã chia các bước cực kỳ chi tiết, từ cách tải file, cài đặt cho đến cách bấm nút.

🩸 HỆ THỐNG AI CHẨN ĐOÁN BỆNH BẠCH CẦU (LEUKEMIA AI)
(Dành cho Bác sĩ & Người sử dụng phổ thông)

Chào mừng bạn! Đây là phần mềm Trí tuệ nhân tạo (AI) giúp phát hiện tế bào ung thư máu (Blast) từ ảnh tiêu bản kính hiển vi. Hệ thống sử dụng công nghệ YOLOv8 kết hợp với SAM (Segment Anything) để đạt độ chính xác cấp độ y tế.


⚙️ BƯỚC 2: CÀI ĐẶT MÔI TRƯỜNG
Nếu máy tính của bạn chưa từng chạy Python, hãy làm theo các bước sau:

Cài đặt Python: Tải và cài đặt Python (phiên bản 3.10 hoặc mới hơn) từ trang chủ python.org.

Lưu ý khi cài: Nhớ tích vào ô "Add Python to PATH" trước khi bấm Install.

Cài đặt thư viện:

Mở cửa sổ dòng lệnh (Bấm phím Windows + R, gõ cmd rồi Enter).

Copy và chạy dòng lệnh sau (Dán vào màn hình đen rồi Enter):
pip install streamlit ultralytics opencv-python pandas pillow torch torchvision
Tiếp theo, chạy dòng lệnh này để cài bộ cắt ảnh SAM:
pip install git+https://github.com/facebookresearch/segment-anything.git
BƯỚC 3: KHỞI ĐỘNG PHẦN MỀM
Trong cửa sổ thư mục chứa 3 file trên, bạn gõ vào thanh địa chỉ phía trên cùng chữ cmd rồi Enter.

Một màn hình đen hiện ra, bạn gõ lệnh sau:
streamlit run app.py
Chờ vài giây, trình duyệt web (Chrome/Cốc Cốc) sẽ tự động bật lên. Đó chính là giao diện phần mềm!
📖 HƯỚNG DẪN SỬ DỤNG
1. Tải ảnh lên
Bấm vào nút "Browse files" to ở giữa màn hình.

Chọn ảnh chụp tế bào máu (đuôi .jpg, .png).

2. Chế độ "Siêu Nhạy" (Zero-Miss)
Nhìn sang cột bên trái (Bảng Điều Khiển).

Kéo thanh trượt "Độ nhạy (Confidence)" về sát bên trái (về 0.01 hoặc 0.00).

Tác dụng: AI sẽ bắt tất cả mọi vật thể, đảm bảo không bỏ sót bất kỳ tế bào nào, dù là nhỏ nhất hay mờ nhất.

3. Chế độ "X-Ray" (Soi Nhân)
Gạt công tắc "🩺 Bật X-Ray (Soi Nhân)" sang phải.

Tác dụng: Lớp màu tô sẽ biến mất. Thay vào đó, bạn sẽ thấy các đường viền màu xanh dương bao quanh nhân tế bào.

Cách đọc: Nếu đường viền xanh dương to, chiếm gần hết tế bào -> Đó là tế bào Ung thư (Blast).

4. Đọc kết quả
Nhìn sang cột bên phải màn hình.

Nếu thấy hộp màu ĐỎ ghi "BẠCH CẦU CẤP (ALL)": Tỷ lệ tế bào ung thư đã vượt quá 20%. Cần đi khám ngay.

Nếu thấy hộp màu VÀNG: Cần theo dõi.

Nếu thấy hộp màu XANH: Chỉ số bình thường.

❓ CÂU HỎI THƯỜNG GẶP (FAQ)
Q: Tại sao lần đầu mở lên lại chậm thế? A: Lần đầu tiên chạy, hệ thống cần tải và nạp các mô hình AI rất nặng (hơn 2GB) vào bộ nhớ. Các lần sau sẽ nhanh hơn.

Q: Máy báo lỗi "No such file or directory: sam_vit_h..."? A: Bạn chưa tải file ở Bước 1, hoặc tải về rồi nhưng chưa chép nó vào cùng thư mục với app.py. Hãy kiểm tra lại.

Q: Tại sao màn hình hiện nhiều khung chồng chéo nhau? A: Do bạn đang để độ nhạy bằng 0. Đây là tính năng để không bỏ sót bệnh. Bạn có thể kéo thanh "Độ nhạy" lên 0.2 hoặc 0.3 để lọc bớt nhiễu nếu muốn nhìn thoáng hơn.
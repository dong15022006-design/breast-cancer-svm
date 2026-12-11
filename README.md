# 🩺 Breast Cancer SVM API & Web App

Dự án bài giảng thực hành Machine Learning: **Triển khai mô hình SVM chẩn đoán ung thư vú (Breast Cancer Wisconsin), thiết kế API với FastAPI, tích hợp xác thực người dùng và deploy trên Render.**

> ⚠️ **Cảnh báo:** Dự án này chỉ phục vụ mục đích **học tập và minh họa kỹ thuật**. Kết quả dự đoán từ mô hình **KHÔNG** thay thế cho chẩn đoán y khoa, xét nghiệm được thẩm định hay quy trình quản lý chất lượng của bác sĩ chuyên khoa.

---

## 🌟 Tính năng chính

- **Machine Learning:** Huấn luyện mô hình Support Vector Machine (SVM) với kernel RBF, sử dụng pipeline chuẩn hóa dữ liệu (StandardScaler) để phân loại u lành tính và ác tính.
- **Đánh giá mô hình:** Tối ưu hóa theo hướng ưu tiên giảm thiểu bỏ sót ca ác tính (tối ưu `recall_macro`).
- **Backend (FastAPI):** Cung cấp REST API phục vụ dự đoán, quản lý phiên bản mô hình và metadata.
- **Xác thực người dùng:** Hệ thống Đăng ký / Đăng nhập bảo mật (sử dụng SQLite, SQLAlchemy và hash mật khẩu bằng Bcrypt). Bắt buộc đăng nhập mới được sử dụng tính năng dự đoán.
- **Giao diện (Frontend):** Thiết kế hiện đại theo phong cách Glassmorphism, responsive, thân thiện với người dùng.

---

## 📊 Hiệu suất Mô hình (Trên tập Test)

- **Accuracy:** ~97.0%
- **Sensitivity (Recall ác tính):** ~97.6%
- **ROC-AUC:** ~0.997

---

## 📁 Cấu trúc thư mục

```text
breast-cancer-svm-api/
│
├── app/
│   ├── __init__.py
│   ├── main.py              # Khởi tạo FastAPI, các routes
│   ├── auth.py              # Logic xác thực (Session, Hash password)
│   ├── database.py          # Kết nối SQLite và Models (SQLAlchemy)
│   ├── artifacts/           # Chứa mô hình (.joblib) và metadata (.json)
│   └── templates/           # Giao diện HTML (Jinja2)
│       ├── base.html
│       ├── login.html
│       ├── register.html
│       └── predict.html
│
├── scripts/
│   └── train.py             # Script huấn luyện và lưu mô hình
│
├── tests/
│   └── test_api.py          # Kiểm thử API
│
├── requirements.txt         # Danh sách thư viện
├── render.yaml              # Cấu hình deploy Render
├── .gitignore
└── README.md
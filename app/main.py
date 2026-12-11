from pathlib import Path
import json
import joblib
import numpy as np
from fastapi import FastAPI, Request, Form, Depends, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.database import get_db, User
from app.auth import (
    hash_password, verify_password,
    create_session_token, require_login,
    get_current_user, SESSION_COOKIE, SESSION_MAX_AGE
)

# --- Nạp model và metadata ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts/breast_cancer_svm.joblib"
META_PATH = BASE_DIR / "artifacts/metadata.json"

if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size == 0:
    raise RuntimeError(f"Model artifact missing or empty: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text(encoding="utf-8"))

app = FastAPI(title="Breast Cancer SVM API", version="1.0.0")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ========== ROUTES XÁC THỰC ==========

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return RedirectResponse(url="/predict", status_code=302)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, error: str = None, success: str = None):
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"error": error, "success": success}
    )


@app.post("/login")
def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(password, user.hashed_password):
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": "Tên đăng nhập hoặc mật khẩu không đúng."}
        )

    token = create_session_token(user.username)
    response = RedirectResponse(url="/predict", status_code=302)
    response.set_cookie(
        key=SESSION_COOKIE, value=token,
        max_age=SESSION_MAX_AGE, httponly=True, samesite="lax"
    )
    return response


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request, error: str = None):
    return templates.TemplateResponse(
        request=request,
        name="register.html",
        context={"error": error}
    )


@app.post("/register")
def register(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    password2: str = Form(...),
    db: Session = Depends(get_db)
):
    if password != password2:
        return templates.TemplateResponse(
            request=request,
            name="register.html",
            context={"error": "Mật khẩu xác nhận không khớp."}
        )
    if len(password) < 6:
        return templates.TemplateResponse(
            request=request,
            name="register.html",
            context={"error": "Mật khẩu phải có ít nhất 6 ký tự."}
        )
    if db.query(User).filter(User.username == username).first():
        return templates.TemplateResponse(
            request=request,
            name="register.html",
            context={"error": "Tên đăng nhập đã tồn tại."}
        )

    new_user = User(username=username, hashed_password=hash_password(password))
    db.add(new_user)
    db.commit()

    return RedirectResponse(url="/login?success=Đăng ký thành công! Vui lòng đăng nhập.", status_code=302)


@app.get("/logout")
def logout():
    response = RedirectResponse(url="/login", status_code=302)
    response.delete_cookie(SESSION_COOKIE)
    return response


# ========== ROUTE DỰ ĐOÁN (BẢO VỆ) ==========

@app.get("/predict", response_class=HTMLResponse)
def predict_page(
    request: Request,
    user: User = Depends(require_login),
    features_json: str = None,
    result: dict = None,
    error: str = None
):
    return templates.TemplateResponse(
        request=request,
        name="predict.html",
        context={
            "username": user.username,
            "features_json": features_json,
            "result": result,
            "error": error
        }
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    user: User = Depends(require_login)
):
    # 1. Nhận toàn bộ dữ liệu từ Form
    form_data = await request.form()
    
    # 2. Chuyển dữ liệu form thành dict, bỏ qua các trường không phải số
    features_dict = {}
    for key, value in form_data.items():
        if key in metadata["feature_names"]:
            try:
                features_dict[key] = float(value)
            except ValueError:
                return templates.TemplateResponse(
                    request=request, name="predict.html",
                    context={"username": user.username, "error": f"Giá trị của '{key}' không hợp lệ."}
                )

    # 3. Kiểm tra xem có đủ 30 đặc trưng không (để chắc chắn)
    expected = metadata["feature_names"]
    if set(expected) != set(features_dict.keys()):
        return templates.TemplateResponse(
            request=request, name="predict.html",
            context={"username": user.username, "error": "Dữ liệu gửi lên không khớp 30 đặc trưng."}
        )

    # 4. Tạo vector theo đúng thứ tự (rất quan trọng)
    try:
        values = np.array([[features_dict[name] for name in expected]])
        if not np.isfinite(values).all():
            raise ValueError("Có giá trị vô cực hoặc NaN")
    except Exception as e:
        return templates.TemplateResponse(
            request=request, name="predict.html",
            context={"username": user.username, "error": f"Lỗi dữ liệu: {e}"}
        )

    # 5. Dự đoán
    pred = int(model.predict(values)[0])
    proba = model.predict_proba(values)[0]

    label_map = {0: "Ác tính (Malignant)", 1: "Lành tính (Benign)"}

    result = {
        "predicted_label": label_map[pred],
        "probability_malignant": f"{proba[0]:.4f}",
        "probability_benign": f"{proba[1]:.4f}",
        "warning": "Kết quả minh họa, không thay thế chẩn đoán y khoa."
    }

    # 6. Trả về giao diện kèm kết quả
    return templates.TemplateResponse(
        request=request,
        name="predict.html",
        context={
            "username": user.username,
            "result": result
        }
    )
from datetime import datetime, timedelta
from typing import Optional

from fastapi import Depends, HTTPException, status, Request
from fastapi.responses import RedirectResponse
from passlib.context import CryptContext
from sqlalchemy.orm import Session
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

from app.database import get_db, User

# --- Cấu hình bảo mật ---
SECRET_KEY = "thay-bang-mot-chuoi-bi-mat-dai-va-kho-doan"  # ĐỔI KHI DEPLOY!
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
serializer = URLSafeTimedSerializer(SECRET_KEY)

# Tên cookie lưu session
SESSION_COOKIE = "session_token"
SESSION_MAX_AGE = 60 * 60 * 24  # 24 giờ


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def create_session_token(username: str) -> str:
    """Tạo token session có chữ ký, chứa username"""
    return serializer.dumps({"username": username})


def verify_session_token(token: str) -> Optional[str]:
    """Trả về username nếu token hợp lệ, ngược lại None"""
    try:
        data = serializer.loads(token, max_age=SESSION_MAX_AGE)
        return data.get("username")
    except (BadSignature, SignatureExpired):
        return None


def get_current_user(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    """Lấy user từ cookie session. Dùng làm dependency bảo vệ route."""
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    username = verify_session_token(token)
    if not username:
        return None
    return db.query(User).filter(User.username == username).first()


def require_login(user: Optional[User] = Depends(get_current_user)):
    """Dependency bắt buộc đăng nhập. Nếu chưa login → chuyển về /login"""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_307_TEMPORARY_REDIRECT,
            headers={"Location": "/login"}
        )
    return user
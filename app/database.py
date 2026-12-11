from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker

# Tạo file database SQLite trong thư mục app
DATABASE_URL = "sqlite:///./app/users.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}  # cần cho SQLite + FastAPI
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)


# Tạo bảng nếu chưa tồn tại
Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency cung cấp database session cho mỗi request"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
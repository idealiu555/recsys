"""认证依赖注入"""

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.security import decode_access_token
from app.models import User

security = HTTPBearer()


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(security)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    payload = decode_access_token(credentials.credentials)
    try:
        uid = int((payload or {}).get("sub"))
    except (ValueError, TypeError):
        raise HTTPException(401, "无法验证凭证", headers={"WWW-Authenticate": "Bearer"}) from None
    user = db.get(User, uid)
    if user is None:
        raise HTTPException(401, "用户不存在")
    if not user.is_active:
        raise HTTPException(403, "用户未激活")
    return user


def optional_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
    ],
    db: Annotated[Session, Depends(get_db)],
) -> User | None:
    return get_current_user(credentials, db) if credentials else None


async def get_current_admin_user(current_user: Annotated[User, Depends(get_current_user)]) -> User:
    """获取当前管理员用户（需要超级用户权限）"""
    if not current_user.is_superuser:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
    return current_user

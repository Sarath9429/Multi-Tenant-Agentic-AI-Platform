"""
auth.py — JWT-based authentication and tenant resolution.

Every API request must carry a Bearer token in the Authorization header.
The token encodes { tenant_id, sub (user_id), exp }.

Multi-tenancy enforcement:
  - get_current_tenant() extracts tenant_id from the JWT and loads the
    Tenant record. All downstream DB queries are automatically scoped
    to this tenant because tenant_id is passed explicitly.
  - No request can access another tenant's data without forging the JWT.

In production, replace the SECRET_KEY with an asymmetric RS256 key pair
and rotate it regularly via a key management service.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.models import Tenant

# JWT config
ALGORITHM     = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours

security = HTTPBearer()


# ─── Token creation ───────────────────────────────────────────────────────────

def create_access_token(tenant_id: str, user_id: str = "system") -> str:
    """
    Create a signed JWT for a tenant.

    Payload:
        sub       : user identifier
        tenant_id : scopes all requests to this tenant
        exp       : expiry timestamp
    """
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub":       user_id,
        "tenant_id": tenant_id,
        "exp":       expire,
    }
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)


# ─── Token validation ─────────────────────────────────────────────────────────

def decode_token(token: str) -> dict:
    """
    Decode and validate a JWT. Raises HTTPException on any failure.
    """
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[ALGORITHM])
        return payload
    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {str(e)}",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ─── FastAPI dependencies ─────────────────────────────────────────────────────

def get_current_tenant(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
) -> Tenant:
    """
    FastAPI dependency: extract tenant from JWT and verify it exists.

    Usage:
        @router.get("/agents")
        def list_agents(tenant: Tenant = Depends(get_current_tenant)):
            ...
    """
    payload   = decode_token(credentials.credentials)
    tenant_id = payload.get("tenant_id")

    if not tenant_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing tenant_id claim",
        )

    tenant = db.query(Tenant).filter(
        Tenant.id == tenant_id,
        Tenant.is_active == True,
    ).first()

    if not tenant:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant not found or deactivated",
        )

    return tenant


def get_current_tenant_id(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    """
    Lightweight dependency: returns only tenant_id without a DB lookup.
    Use this when you only need the ID for scoping queries.
    """
    payload = decode_token(credentials.credentials)
    tenant_id = payload.get("tenant_id")
    if not tenant_id:
        raise HTTPException(status_code=401, detail="Missing tenant_id in token")
    return tenant_id

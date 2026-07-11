"""
tenants.py — Tenant management endpoints.

Routes:
    POST   /tenants/              Create a new tenant (admin use)
    GET    /tenants/me            Get current tenant from JWT
    GET    /tenants/{tenant_id}   Get tenant by ID
    DELETE /tenants/{tenant_id}   Deactivate tenant

These routes are typically called by a platform admin, not by end-users.
In production, protect POST/DELETE with an admin-only role claim in the JWT.
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.auth import get_current_tenant, create_access_token
from app.models.models import Tenant
from app.models.schemas import TenantCreate, TenantResponse, MessageResponse

router = APIRouter(prefix="/tenants", tags=["Tenants"])


# ─── Create tenant ────────────────────────────────────────────────────────────

@router.post("/", response_model=dict, status_code=status.HTTP_201_CREATED)
def create_tenant(payload: TenantCreate, db: Session = Depends(get_db)):
    """
    Register a new company on the platform.
    Returns the tenant record AND a JWT token they can use for subsequent calls.

    Design note: In production, this would be behind an admin guard.
    For the prototype, it's open to allow easy onboarding testing.
    """
    # Check slug uniqueness
    existing = db.query(Tenant).filter(Tenant.slug == payload.slug).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Tenant with slug '{payload.slug}' already exists",
        )

    tenant = Tenant(name=payload.name, slug=payload.slug)
    db.add(tenant)
    db.flush()   # Flush to get the generated ID before commit

    # Generate JWT for this tenant
    token = create_access_token(tenant_id=tenant.id)

    db.commit()
    db.refresh(tenant)

    return {
        "tenant":       TenantResponse.model_validate(tenant),
        "access_token": token,
        "token_type":   "bearer",
        "message":      "Tenant created. Use access_token for all subsequent API calls.",
    }


# ─── Get current tenant ───────────────────────────────────────────────────────

@router.get("/me", response_model=TenantResponse)
def get_my_tenant(tenant: Tenant = Depends(get_current_tenant)):
    """Return the tenant associated with the current JWT."""
    return tenant


# ─── Get tenant by ID ─────────────────────────────────────────────────────────

@router.get("/{tenant_id}", response_model=TenantResponse)
def get_tenant(
    tenant_id: str,
    db: Session = Depends(get_db),
    current: Tenant = Depends(get_current_tenant),
):
    """
    Fetch a tenant by ID.
    Tenants can only retrieve their own record (enforced by matching IDs).
    """
    if tenant_id != current.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: cannot view another tenant's record",
        )
    return current


# ─── Deactivate tenant ───────────────────────────────────────────────────────

@router.delete("/{tenant_id}", response_model=MessageResponse)
def deactivate_tenant(
    tenant_id: str,
    db: Session = Depends(get_db),
    current: Tenant = Depends(get_current_tenant),
):
    """Soft-delete: sets is_active=False rather than deleting the record."""
    if tenant_id != current.id:
        raise HTTPException(status_code=403, detail="Access denied")

    current.is_active = False
    db.commit()
    return {"message": f"Tenant '{current.name}' deactivated successfully."}

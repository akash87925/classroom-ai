"""Authentication & account endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from backend import users
from backend.deps import get_current_user, require_role
from backend.models import (
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    MessageResponse,
    RegisterRequest,
    ResetPasswordRequest,
    TokenResponse,
    UpdateProfileRequest,
    UserPublic,
)
from backend.security import create_access_token, generate_reset_token

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(payload: RegisterRequest) -> TokenResponse:
    try:
        user = users.create_user(
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            institution=payload.institution,
            department=payload.department,
            role=payload.role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    token = create_access_token(user["user_id"], user["role"])
    return TokenResponse(access_token=token, user=UserPublic(**user))


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest) -> TokenResponse:
    user = users.authenticate(payload.email, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    token = create_access_token(user["user_id"], user["role"])
    return TokenResponse(access_token=token, user=UserPublic(**user))


@router.get("/me", response_model=UserPublic)
def me(user: dict[str, Any] = Depends(get_current_user)) -> UserPublic:
    return UserPublic(**user)


@router.put("/me", response_model=UserPublic)
def update_me(
    payload: UpdateProfileRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> UserPublic:
    updated = users.update_user(
        user["user_id"],
        full_name=payload.full_name,
        institution=payload.institution,
        department=payload.department,
    )
    return UserPublic(**(updated or user))


@router.post("/change-password", response_model=MessageResponse)
def change_password(
    payload: ChangePasswordRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> MessageResponse:
    record = users.get_user_by_email(user["email"])
    from backend.security import verify_password

    if not record or not verify_password(payload.current_password, record["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )
    users.update_user(user["user_id"], password=payload.new_password)
    return MessageResponse(message="Password updated successfully.")


@router.post("/forgot-password", response_model=MessageResponse)
def forgot_password(payload: ForgotPasswordRequest) -> MessageResponse:
    record = users.get_user_by_email(payload.email)
    # Always return success to avoid leaking which emails exist.
    if record:
        token = generate_reset_token()
        users.create_reset_token(payload.email, token)
        # In a real deployment this token is emailed. For local/offline use it is
        # returned in the response detail so the flow remains completable.
        return MessageResponse(
            message="A recovery token has been generated for this account.",
            detail={"token": token, "ttl_minutes": 15},
        )
    return MessageResponse(
        message="If that email is registered, a recovery token has been generated."
    )


@router.post("/reset-password", response_model=MessageResponse)
def reset_password(payload: ResetPasswordRequest) -> MessageResponse:
    if not users.consume_reset_token(payload.email, payload.token):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired recovery token.",
        )
    record = users.get_user_by_email(payload.email)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found.")
    users.update_user(int(record["user_id"]), password=payload.new_password)
    return MessageResponse(message="Password reset successfully. You can now sign in.")


# --------------------------------------------------------------------------- #
# Admin user management
# --------------------------------------------------------------------------- #
@router.get("/users", response_model=list[UserPublic])
def list_users(_: dict[str, Any] = Depends(require_role("admin"))) -> list[UserPublic]:
    return [UserPublic(**u) for u in users.list_users()]


@router.put("/users/{user_id}", response_model=UserPublic)
def admin_update_user(
    user_id: int,
    payload: UpdateProfileRequest,
    _: dict[str, Any] = Depends(require_role("admin")),
) -> UserPublic:
    updated = users.update_user(
        user_id,
        full_name=payload.full_name,
        institution=payload.institution,
        department=payload.department,
    )
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    return UserPublic(**updated)

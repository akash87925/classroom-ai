"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

import re
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, Field

# Email is validated in-process to keep the backend free of external
# dependencies (the standard-library-only design is a project constraint).
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _validate_email(value: str) -> str:
    value = value.strip().lower()
    if not _EMAIL_RE.match(value):
        raise ValueError("Enter a valid email address.")
    return value


Email = Annotated[str, AfterValidator(_validate_email)]


class RegisterRequest(BaseModel):
    email: Email
    password: str = Field(min_length=6, max_length=128)
    full_name: str = ""
    institution: str = ""
    department: str = ""
    role: str = "researcher"


class LoginRequest(BaseModel):
    email: Email
    password: str
    remember: bool = True


class ForgotPasswordRequest(BaseModel):
    email: Email


class ResetPasswordRequest(BaseModel):
    email: Email
    token: str
    new_password: str = Field(min_length=6, max_length=128)


class UpdateProfileRequest(BaseModel):
    full_name: str | None = None
    institution: str | None = None
    department: str | None = None


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=6, max_length=128)


class UserPublic(BaseModel):
    user_id: int
    email: str
    full_name: str | None = None
    institution: str | None = None
    department: str | None = None
    role: str
    api_key: str | None = None
    is_active: bool = True
    created_at: str | None = None
    last_login: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic


class SettingsPatch(BaseModel):
    confidence: float | None = None
    iou: float | None = None
    imgsz: int | None = None
    device: str | None = None
    detect_every: int | None = None
    db_sample_every: int | None = None
    smoothing: int | None = None
    min_obs: int | None = None
    show_confidence: bool | None = None
    show_ids: bool | None = None
    store_processed_video: bool | None = None
    retention_days: int | None = None
    theme: str | None = None


class MessageResponse(BaseModel):
    message: str
    detail: dict[str, Any] | None = None

"""Wire format shared by the Blender client and the asynchronous API."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import FPS

Scalar = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-10000, le=10000)]
Vec2 = tuple[Scalar, Scalar]
Vec3 = tuple[Scalar, Scalar, Scalar]
Frame = Annotated[int, Field(strict=True, ge=0, lt=300)]
Format = Literal["json", "bvh", "npz"]


class FullBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["fullbody"]
    frame_indices: list[Frame] = Field(min_length=1, max_length=300)
    local_joints_rot: list[list[Vec3]] = Field(max_length=300)
    root_positions: list[Vec3] = Field(max_length=300)
    smooth_root_2d: list[Vec2] | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def check_shapes(self):
        n = len(self.frame_indices)
        if len(self.local_joints_rot) != n or len(self.root_positions) != n:
            raise ValueError("Expected one pose and one root position per frame index")
        if {len(pose) for pose in self.local_joints_rot} not in ({30}, {77}):
            raise ValueError("Use a consistent SOMA-30 or SOMA-77 layout")
        if self.smooth_root_2d is not None and len(self.smooth_root_2d) != n:
            raise ValueError("Expected one smooth root point per frame index")
        return self


class MotionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=800)
    duration: float = Field(default=4.0, ge=1, le=10, strict=True, allow_inf_nan=False)
    steps: int = Field(default=30, ge=2, le=100, strict=True)
    seed: int | None = Field(default=None, ge=0, le=4294967295, strict=True)
    constraints: list[FullBody] = Field(default_factory=list, max_length=300)

    @property
    def frames(self):
        return round(self.duration * FPS)

    @model_validator(mode="after")
    def check_frames(self):
        indices = [i for item in self.constraints for i in item.frame_indices]
        if len(indices) != len(set(indices)) or any(index >= self.frames for index in indices):
            raise ValueError("Frame indices must be unique and inside the requested clip")
        return self

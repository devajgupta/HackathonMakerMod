"""Inference-related models."""

from typing import Optional

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    """Inference start request."""

    policy_path: str = Field(..., description="Path to the trained policy (local folder or HF repo)")
    repo_id: str = Field(..., description="HuggingFace repo ID for evaluation results (username/eval_dataset)")
    single_task: str = Field(..., description="Task description (should match training task)")
    num_episodes: int = Field(10, description="Number of evaluation episodes")
    episode_time_s: int = Field(50, description="Episode duration in seconds")
    display_data: bool = Field(True, description="Whether to show visualization")
    max_relative_target: Optional[float] = Field(
        None,
        description="Cap on degrees-per-step any joint can move. None = uncapped (policy natural speed).",
    )


class InferenceResponse(BaseModel):
    """Inference start response."""

    process_id: str = Field(..., description="Process identifier for tracking")
    message: str = Field(..., description="Status message")


class PipelineStage(BaseModel):
    """One stage of a chained policy pipeline."""

    policy_path: str = Field(..., description="HF repo or local path to the policy")
    repo_id: str = Field(..., description="HF repo ID to save eval results for this stage")
    num_episodes: int = Field(1, description="Episodes to run for this stage")
    task: str = Field(..., description="Task description (matches training task for this policy)")
    episode_time_s: int = Field(50, description="Episode duration in seconds")


class PipelineInferenceRequest(BaseModel):
    """Request to run multiple policies in sequence on a single robot connection."""

    stages: list[PipelineStage] = Field(..., description="Ordered list of pipeline stages")
    display_data: bool = Field(True, description="Whether to show visualization")
    fps: int = Field(30, description="Control loop fps")
    max_relative_target: Optional[float] = Field(
        None,
        description="Cap on degrees-per-step any joint can move. None = uncapped (policy natural speed).",
    )

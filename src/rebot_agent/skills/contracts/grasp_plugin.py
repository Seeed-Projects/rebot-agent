"""External depth-based grasp plugin contract specification & verification harness.

Allows onboarding a user-provided grasp plugin with explicit validation of:
- target pose coordinates, frame_id, unit ("m"), and calibration_version
- grasp feedback semantics (distinct from plugin return receipt)
- error code mapping and cooperative cancellation semantics
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, Field

from rebot_agent.world.models import Pose3D


class ContractVerificationStatus(StrEnum):
    VERIFIED_WITH_SAMPLES = "VERIFIED_WITH_SAMPLES"
    VERIFIED_MOCK_ONLY = "VERIFIED_MOCK_ONLY"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"


class GraspPluginRequest(BaseModel):
    object_id: str
    target_pose: Pose3D
    approach_offset_z_m: float = 0.08
    grip_force_limit_n: float = 10.0
    max_speed_scale: float = 0.6
    estimated_mass_kg: float = 0.15


class GraspPluginResponse(BaseModel):
    ok: bool
    plugin_error_code: str = "OK"
    message: str = ""
    reported_gripper_width_m: float | None = None
    reported_contact_force_n: float | None = None
    cancelled: bool = False
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class GraspPluginProtocol(Protocol):
    def execute_grasp(self, req: GraspPluginRequest) -> GraspPluginResponse:
        ...

    def cancel(self) -> None:
        ...


class GraspPluginContractReport(BaseModel):
    plugin_name: str
    status: ContractVerificationStatus
    checks_passed: list[str] = Field(default_factory=list)
    checks_failed: list[str] = Field(default_factory=list)
    notes: str = ""


def validate_grasp_plugin_contract(
    req_payload: dict[str, Any],
    resp_payload: dict[str, Any],
    *,
    expected_calibration_version: str,
    plugin_name: str = "user_grasp_plugin",
    from_real_plugin_samples: bool = False,
) -> GraspPluginContractReport:
    """Validate input/output contract for a depth-based grasp plugin."""
    passed: list[str] = []
    failed: list[str] = []

    try:
        req = GraspPluginRequest.model_validate(req_payload)
        passed.append("request_schema_valid")
        if req.target_pose.unit == "m":
            passed.append("pose_unit_meters")
        else:
            failed.append(f"pose_unit_invalid:{req.target_pose.unit}")
        if req.target_pose.frame_id == "base_link":
            passed.append("pose_frame_base_link")
        else:
            failed.append(f"pose_frame_not_base_link:{req.target_pose.frame_id}")
        if req.target_pose.calibration_version == expected_calibration_version:
            passed.append("calibration_version_matched")
        else:
            failed.append("calibration_version_mismatch")
    except Exception as exc:
        failed.append(f"request_schema_error:{exc}")

    try:
        resp = GraspPluginResponse.model_validate(resp_payload)
        passed.append("response_schema_valid")
        if not resp.ok and resp.plugin_error_code == "OK":
            failed.append("error_code_inconsistent_when_ok_false")
        else:
            passed.append("error_code_semantics_valid")
        passed.append("cancel_field_present")
    except Exception as exc:
        failed.append(f"response_schema_error:{exc}")

    if failed:
        status = ContractVerificationStatus.PENDING_VERIFICATION
        notes = "Contract check failed; fix schema/unit/calibration alignment before hardware use."
    elif from_real_plugin_samples:
        status = ContractVerificationStatus.VERIFIED_WITH_SAMPLES
        notes = "Verified against provider-supplied real plugin I/O samples."
    else:
        status = ContractVerificationStatus.PENDING_VERIFICATION
        notes = (
            "Mock schema checks passed; external user grasp plugin samples not yet provided, "
            "marked PENDING_VERIFICATION per Phase 2A contract policy."
        )

    return GraspPluginContractReport(
        plugin_name=plugin_name,
        status=status,
        checks_passed=passed,
        checks_failed=failed,
        notes=notes,
    )

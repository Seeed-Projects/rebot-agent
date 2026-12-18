"""PostConditionVerifier: verifies physical action outcomes using fresh post-action
sensor observations rather than trusting skill return receipts alone.
"""

from __future__ import annotations

import math

from pydantic import BaseModel

from rebot_agent.planner.plan_schema import PlanStep
from rebot_agent.skills.sdk import SkillErrorCode, SkillManifest, SkillResult
from rebot_agent.world.models import Pose3D, WorldSnapshot


class VerificationResult(BaseModel):
    passed: bool
    outcome: str = "verified"  # verified | empty_grasp_conflict | target_not_in_zone | stale_evidence | failed
    reason: str = "OK"
    should_reperceive: bool = False
    allow_replan: bool = False


class PostConditionVerifier:
    """Validates expected postconditions strictly against fresh post-action observations."""

    def verify(
        self,
        step: PlanStep,
        manifest: SkillManifest,
        result: SkillResult,
        *,
        post_obs: WorldSnapshot,
        pre_obs: WorldSnapshot,
    ) -> VerificationResult:
        if not result.ok:
            return VerificationResult(
                passed=False,
                outcome="skill_failed",
                reason=result.message or f"Skill returned {result.error_code.value}",
                should_reperceive=True,
                allow_replan=not ("grasp" in manifest.tags and result.error_code == SkillErrorCode.GRASP_EMPTY),
            )

        if result.metadata.get("dry_run") is True:
            return VerificationResult(
                passed=True,
                outcome="verified",
                reason="Dry-run completed without physical motion.",
            )

        action_end = result.finished_at
        postconditions = step.expected_postconditions or manifest.expected_postconditions

        for cond in postconditions:
            if cond == "holding_object":
                vr = self._verify_holding_object(step, result, post_obs, pre_obs, action_end)
                if not vr.passed:
                    return vr
            elif cond == "object_in_target_zone":
                vr = self._verify_object_in_target_zone(step, result, post_obs, action_end)
                if not vr.passed:
                    return vr
            elif cond == "gripper_empty":
                if post_obs.gripper_feedback.sampled_at < action_end:
                    return VerificationResult(
                        passed=False,
                        outcome="stale_evidence",
                        reason="Gripper feedback predates action completion; outcome unknown.",
                        should_reperceive=True,
                        allow_replan=False,
                    )
                if post_obs.gripper_feedback.is_holding_detected:
                    return VerificationResult(
                        passed=False,
                        outcome="failed",
                        reason="Gripper still detects a held object after release.",
                        should_reperceive=True,
                        allow_replan=False,
                    )
            elif cond == "world.objects_fresh":
                if not post_obs.is_fresh("objects", max_age_sec=5.0):
                    return VerificationResult(
                        passed=False,
                        outcome="stale_evidence",
                        reason="World object observations are stale.",
                        should_reperceive=True,
                        allow_replan=True,
                    )
            elif cond == "arm_homed":
                if post_obs.arm.sampled_at < action_end:
                    return VerificationResult(
                        passed=False,
                        outcome="stale_evidence",
                        reason="Arm feedback predates homing completion.",
                        should_reperceive=False,
                        allow_replan=False,
                    )

        return VerificationResult(passed=True, outcome="verified", reason="Postconditions verified by sensor observations.")

    def _verify_holding_object(
        self,
        step: PlanStep,
        result: SkillResult,
        post_obs: WorldSnapshot,
        pre_obs: WorldSnapshot,
        action_end: float,
    ) -> VerificationResult:
        obj_id = str(result.output.get("object_id") or step.params.get("object_id", ""))
        fb = post_obs.gripper_feedback

        if fb.sampled_at < action_end:
            return VerificationResult(
                passed=False,
                outcome="stale_evidence",
                reason="Post-pick gripper observation is stale; refusing to assume grasp succeeded.",
                should_reperceive=True,
                allow_replan=False,
            )

        # Check visual observation of target object after pick
        post_obj = post_obs.find_object(obj_id) if obj_id else None
        pre_obj = pre_obs.find_object(obj_id) if obj_id else None
        still_at_original_pose = False
        shifted_to_new_pose = False
        if post_obj is not None and pre_obj is not None:
            dist = post_obj.pose.distance_to(pre_obj.pose)
            if dist < 0.03 and post_obj.pose.z < 0.09:
                still_at_original_pose = True
            elif not fb.is_holding_detected and dist >= 0.03 and post_obj.pose.z < 0.09:
                shifted_to_new_pose = True

        # Target physically shifted to a new location on the desk -> allow re-perceive + dynamic replan
        if shifted_to_new_pose:
            return VerificationResult(
                passed=False,
                outcome="object_shifted",
                reason=(
                    f"Target '{obj_id}' shifted to new desktop pose "
                    f"({post_obj.pose.x:.3f}, {post_obj.pose.y:.3f}, {post_obj.pose.z:.3f}) before grasp; "
                    "triggering re-perception and dynamic replan."
                ),
                should_reperceive=True,
                allow_replan=True,
            )

        # Detect receipt vs physical observation conflict (e.g. empty grasp while plugin returned ok=True)
        if not fb.is_holding_detected or still_at_original_pose:
            return VerificationResult(
                passed=False,
                outcome="empty_grasp_conflict",
                reason=(
                    f"Empty grasp detected for '{obj_id}': skill reported success, but post-action "
                    f"observation shows gripper_holding={fb.is_holding_detected} and "
                    f"still_at_original_pose={still_at_original_pose}. Halting carry and forbidding retry."
                ),
                should_reperceive=True,
                allow_replan=False,
            )

        if fb.held_object_hint and obj_id and fb.held_object_hint != obj_id:
            return VerificationResult(
                passed=False,
                outcome="empty_grasp_conflict",
                reason=f"Gripper holds '{fb.held_object_hint}' instead of target '{obj_id}'.",
                should_reperceive=True,
                allow_replan=False,
            )

        return VerificationResult(passed=True, outcome="verified", reason="Gripper & vision confirm object held.")

    def _verify_object_in_target_zone(
        self,
        step: PlanStep,
        result: SkillResult,
        post_obs: WorldSnapshot,
        action_end: float,
    ) -> VerificationResult:
        obj_id = str(result.output.get("object_id") or step.params.get("object_id", ""))
        target_zone = result.output.get("target_zone") or step.params.get("target_zone")
        placed_pose_raw = result.output.get("placed_pose")

        if post_obs.objects_updated_at < action_end:
            return VerificationResult(
                passed=False,
                outcome="stale_evidence",
                reason="Post-place visual observation predates release; cannot confirm placement.",
                should_reperceive=True,
                allow_replan=False,
            )

        obj = post_obs.find_object(obj_id) if obj_id else None
        if obj is None:
            return VerificationResult(
                passed=False,
                outcome="target_not_in_zone",
                reason=f"Post-place observation could not identify object '{obj_id}'.",
                should_reperceive=True,
                allow_replan=False,
            )

        if target_zone:
            if obj.zone != target_zone:
                return VerificationResult(
                    passed=False,
                    outcome="target_not_in_zone",
                    reason=(
                        f"Post-place observation shows '{obj.object_id}' in zone '{obj.zone}', "
                        f"expected '{target_zone}'."
                    ),
                    should_reperceive=True,
                    allow_replan=False,
                )
        elif placed_pose_raw:
            tp = Pose3D.model_validate(placed_pose_raw)
            dist = math.sqrt((obj.pose.x - tp.x) ** 2 + (obj.pose.y - tp.y) ** 2)
            if dist > 0.08:
                return VerificationResult(
                    passed=False,
                    outcome="target_not_in_zone",
                    reason=f"Object '{obj.object_id}' is {dist:.3f}m away from target place pose.",
                    should_reperceive=True,
                    allow_replan=False,
                )

        return VerificationResult(
            passed=True,
            outcome="verified",
            reason=f"Post-place observation verified '{obj.object_id}' in target zone '{target_zone or obj.zone}'.",
        )

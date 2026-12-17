"""Unified registration entrypoint for all native Robot Runtime MCP Tools.

Each category lives in its own focused module:
- `state_tools.py`    -> `robot_state`      (robot / world / safety / hardware / capabilities / all)
- `camera_tools.py`   -> `camera_capture`   (live USB/sim camera JPEG frame + MCP ImageContent)
- `vision_tools.py`   -> `vision_detect` & `vision_segment` (YuNet/YOLOv8n/VLM detection + FastSAM segmentation)
- `tracking_tools.py` -> `tracking_control` (lock-free live framing/distance/retarget/pause/stop control)
- `task_tools.py`     -> `task_control`     (status / list / pause / resume / cancel / confirm / soft_stop)
- `plan_tools.py`     -> `plan_execute`     (submit / replace_remaining)
- `skill_tools.py`    -> `skill_manage`     (list / load / read_resource / run_workflow)
- `teach_tools.py`    -> `teach_skill`      (kinesthetic teaching recording, tool placeholders & optimization)
- `landmark_tools.py` -> `landmark_manage`  (skill-scoped 6-DoF spatial landmark marking)
- `drag_tools.py`     -> `drag_mode`        (unlimited free-drag / zero-gravity mode)
- `memory_tools.py`   -> `memory_manage`    (read / save / delete)

Security invariant:
- Safety reset / E-stop latch clearing (`reset_safety`, `clear_estop_latch`, `unblock_motion`)
  are NEVER registered here and MUST ONLY be invoked by an explicit human operator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rebot_agent.robot_runtime.tools.camera_tools import register_camera_tools
from rebot_agent.robot_runtime.tools.drag_tools import register_drag_tools
from rebot_agent.robot_runtime.tools.landmark_tools import register_landmark_tools
from rebot_agent.robot_runtime.tools.memory_tools import register_memory_tools
from rebot_agent.robot_runtime.tools.plan_tools import register_plan_tools
from rebot_agent.robot_runtime.tools.registry import ToolRegistry
from rebot_agent.robot_runtime.tools.skill_tools import register_skill_tools
from rebot_agent.robot_runtime.tools.state_tools import register_state_tools
from rebot_agent.robot_runtime.tools.task_tools import register_task_tools
from rebot_agent.robot_runtime.tools.teach_tools import register_teach_tools
from rebot_agent.robot_runtime.tools.tracking_tools import register_tracking_tools
from rebot_agent.robot_runtime.tools.vision_tools import register_vision_tools

if TYPE_CHECKING:
    from rebot_agent.robot_runtime.runtime import RobotRuntime


def register_builtin_runtime_tools(rt: RobotRuntime, registry: ToolRegistry) -> None:
    """Register all cohesive native Robot Runtime category tools into `registry`."""
    register_state_tools(rt, registry)
    register_camera_tools(rt, registry)
    register_vision_tools(rt, registry)
    register_tracking_tools(rt, registry)
    register_task_tools(rt, registry)
    register_plan_tools(rt, registry)
    register_skill_tools(rt, registry)
    register_teach_tools(rt, registry)
    register_landmark_tools(rt, registry)
    register_drag_tools(rt, registry)
    register_memory_tools(rt, registry)

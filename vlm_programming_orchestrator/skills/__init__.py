"""Independently callable pipeline skills.

Import a skill module and call its functions directly, e.g.::

    from vlm_programming_orchestrator.skills import perception
    image, depth_frame, depth_intrinsic, depth_image = perception.capture_image(detector)

or look skills up by descriptor name with `get_skill("CaptureImage")`.
"""

from .base import SkillSpec, get_skill, list_skills, skill

__all__ = ["SkillSpec", "get_skill", "list_skills", "skill"]

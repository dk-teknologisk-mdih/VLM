"""Skills that ask the operator for input or approval."""

from ..human_review import ask_human_review_with_feedback
from ..human_review import ask_skip_validation as _ask_skip_validation_dialog
from .base import BLOCK_STACKING, INTERACTION, skill


@skill(
    category=INTERACTION,
    use_cases=(BLOCK_STACKING,),
    params={"display_name": ("string", "Monitor to show the wizard on, e.g. DISPLAY2")},
    outputs={"gui_config": ("object", "Task configuration chosen by the user, null if cancelled")},
)
def get_user_input(display_name=None):
    """Opens the task wizard GUI and returns the configuration the user chose."""
    from ..gui import get_user_input as run_wizard  # pylint: disable=C0415
    return run_wizard(display_name=display_name)


@skill(
    category=INTERACTION,
    resources=("events",),
    params={},
    outputs={
        "approved": ("boolean", "Whether the operator approved the simulated behaviour"),
        "feedback": ("string", "Operator feedback when rejected"),
    },
)
def human_review(events=None):
    """Asks the operator to approve the simulated behaviour or give feedback."""
    if events is not None:
        return events.request_human_review()
    return ask_human_review_with_feedback()


@skill(
    category=INTERACTION,
    resources=("events",),
    params={},
    outputs={"skip": ("boolean", "Whether the operator chose to skip validation")},
)
def ask_skip_validation(events=None):
    """Asks the operator whether to skip validation when the verifier is unavailable."""
    if events is not None:
        return events.request_skip_validation()
    return _ask_skip_validation_dialog()

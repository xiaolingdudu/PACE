"""Exact prompt strings released by open-compass/MMBench-GUI for L2."""

from __future__ import annotations


L2_SYSTEM_PROMPT_DEFAULT = (
    "You are a GUI agent. You are given a task and a screenshot of the screen. "
    "You need to finish this task following instructions from users."
)

L2_USER_PROMPT_DEFAULT = (
    "Output only the coordinate (x,y) of one point in your response. "
    "What element matches the following task: {instruction}"
)

# Released ``models/local_uitars.py`` preprocessing and generation settings.
L2_UI_TARS_MIN_PIXELS = 100 * 28 * 28
L2_UI_TARS_MAX_PIXELS = 16384 * 28 * 28
L2_UI_TARS_MAX_NEW_TOKENS = 512

# Copied byte-for-byte from models/local_uitars.py::GROUNDING_DOUBAO in the
# released MMBench-GUI repository.  The doubled quote after </point> is present
# in the official source and is intentionally preserved for reproducibility.
L2_UI_TARS_PROMPT = """You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task. \n\n## Output Format\n\nAction: ...\n\n\n## Action Space\nclick(point='<point>x1 y1</point>'')\n\n## User Instruction
{instruction}"""


UI_TARS_NATIVE_PROMPT = """You are a GUI agent. You are given a task and a screenshot. You need to perform the next action to complete the task.

## Output Format
Action: ...

## Action Space
click(point='x1 y1')

## User Instruction
{instruction}"""


def ui_tars_prompt_for_protocol(protocol: str | None) -> str:
    if protocol == "mmbench_gui_l2":
        return L2_UI_TARS_PROMPT
    return UI_TARS_NATIVE_PROMPT

"""Single source of truth for the method ablation matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Proposal = Literal["none", "ui", "grid"]
Selection = Literal["none", "query", "random", "all"]
Guidance = Literal["none", "soft", "hard"]
Localizer = Literal["direct", "standard_zoom", "emz"]


@dataclass(frozen=True)
class AblationVariant:
    name: str
    proposal: Proposal
    selection: Selection
    guidance: Guidance
    localizer: Localizer
    description: str


def _variant(name, proposal, selection, guidance, localizer, description):
    return AblationVariant(name, proposal, selection, guidance, localizer, description)


ABLATION_VARIANTS = {
    # Main factorial ablation: localization refinement and structure guidance.
    "direct": _variant("direct", "none", "none", "none", "direct",
                       "One-shot grounding on the original screenshot."),
    "standard_zoom": _variant("standard_zoom", "none", "none", "none", "standard_zoom",
                              "Use the EMZ viewport sequence but always accept the child view."),
    "emz": _variant("emz", "none", "none", "none", "emz",
                    "Evidence-monotonic refinement without region guidance."),
    "guided_direct": _variant("guided_direct", "ui", "query", "soft", "direct",
                              "Structure guidance with one-shot grounding."),
    "guided_zoom": _variant("guided_zoom", "ui", "query", "soft", "standard_zoom",
                            "Add soft region guidance to the always-accept zoom control."),
    "full": _variant("full", "ui", "query", "soft", "emz",
                     "Complete method."),
    # Design controls.
    "grid_full": _variant("grid_full", "grid", "query", "soft", "emz",
                          "Replace UI-aware proposals with a same-K geometric partition."),
    "random_full": _variant("random_full", "ui", "random", "soft", "emz",
                            "Replace query-aware selection with random regions."),
    "all_regions_full": _variant("all_regions_full", "ui", "all", "soft", "emz",
                                 "Highlight every proposed region."),
    "hard_crop_full": _variant("hard_crop_full", "ui", "query", "hard", "emz",
                               "Hard-crop the union of the same selected top-k regions."),
}


def get_ablation_variant(name: str) -> AblationVariant:
    try:
        return ABLATION_VARIANTS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown ablation {name!r}; choose from "
            f"{', '.join(ABLATION_VARIANTS)}."
        ) from exc

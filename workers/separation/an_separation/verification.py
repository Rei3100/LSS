"""Verify routed candidates and independently confirm removal targets."""
from __future__ import annotations

from an_separation import plan, verify


def _target_decision(workspace, route, words, tagger, window, *, removal=False):
    import numpy as np

    output = workspace.audio(route.expression)
    parent = workspace.audio(route.parent)
    if window is not None:
        start, end = window.bounds(len(output) / workspace.rate)
        output, parent, words = verify.within(output, parent, words, workspace.rate, start, end)
    tags = tagger.seconds(output, workspace.rate) if route.classes else None
    support = None
    if removal and route.family == "sound" and route.classes:
        support = verify.removal_support(tags, route.classes)
        tags = tags.copy()
        tags[np.ix_(~support, [verify.audioset.INDEX[name] for name in route.classes])] = 0.0
    instrument = route.expression.get("instrument") if route.expression.get("node") == "text" else None
    decision = verify.decide(output, parent, workspace.rate, classes=route.classes, family=route.family,
                             tags=tags, frames=words, parent_presence=bool(instrument) and words is not None,
                             allow_brief_extraction=not removal)
    if removal and words is not None and decision.present:
        # Removing material has a higher cost than exposing an uncertain extract.
        # Require independent AudioSet confirmation as well as the text detector.
        tagged = verify.decide(output, parent, workspace.rate, classes=route.classes,
                               family=route.family, tags=tags) if route.classes else None
        transient = (support is not None and "text" in plan.engines(route.expression)
                     and tagged is not None and not tagged.present
                     and verify.removal_coincident_frames(output, parent, workspace.rate, tags,
                                                          route.classes, words) >= verify.FRAME_PRESENT_FRAMES)
        if transient:
            decision.reasons.append("removal_short_effect_jointly_confirmed")
            # Zero-vs-zero rival ties are not positive support for a new
            # short-effect removal. Keep the existing long-effect path exact.
            support &= tags[:, [verify.audioset.INDEX[name] for name in route.classes]].max(axis=1) \
                >= verify.PRESENT_PROBABILITY
        if tagged is None or (not tagged.present and not transient) or not verify._frames_heard(
                words.output, verify.second_rms_db(output, workspace.rate) >= verify.ENERGY_FLOOR_DBFS):
            decision.present = False
            decision.outcome = "not_extracted"
            decision.reasons.append("removal_needs_independent_target_confirmation")
    if removal and support is not None:
        decision.keep &= support[:len(decision.keep)]
        if decision.keep_frames is not None:
            from an_separation import pe_frame

            supported_frames = np.repeat(support, pe_frame.FRAMES_PER_SECOND)
            length = min(len(supported_frames), len(decision.keep_frames))
            decision.keep_frames[:length] &= supported_frames[:length]
            decision.keep_frames[length:] = False
    return output, decision


def _remove_verified(workspace, targets, frames, tagger, window):
    """Subtract only independently confirmed targets, preserving the rest of source.

    An absent target is a no-op, never an empty wanted remainder. Conflicting
    parent/output evidence is held. The time window belongs to the removed sound,
    not the full-length remainder. Text estimates with overlapping supports are
    held rather than double-subtracted from the same recorded material.
    """
    import numpy as np

    output = workspace.audio(plan.SOURCE).copy()
    details = {"policy": "verified-removal-v1", "targets": [], "outcome": "unchanged"}
    contributions = []
    for route, words in zip(targets, frames):
        component, decision = _target_decision(workspace, route, words, tagger, window, removal=True)
        evidence = decision.summary()
        evidence["route"] = plan.canonical(route.expression)
        details["targets"].append(evidence)
        if decision.outcome == "not_extracted":
            details["outcome"] = "held"
            return None, details
        if not decision.present:
            continue
        # A text separator cannot authorize removing sound it invented evidence
        # for: the same words must also be confirmed in the recorded parent.
        if words is not None:
            parent = workspace.audio(route.parent)
            if window is not None:
                start, end = window.bounds(len(parent) / workspace.rate)
                _, parent, words = verify.within(parent, parent, words, workspace.rate, start, end)
            if not verify._frames_heard(words.parent, verify.second_rms_db(parent, workspace.rate)
                                        >= verify.ENERGY_FLOOR_DBFS):
                details["outcome"] = "held"
                evidence["reasons"].append("removal_words_not_confirmed_in_parent")
                return None, details
        removed = verify.apply_keep(component, workspace.rate, decision.keep, decision.keep_frames)
        if window is not None:
            start, end = window.bounds(len(removed) / workspace.rate)
            removed[:int(round(start * workspace.rate))] = 0.0
            removed[int(round(end * workspace.rate)):] = 0.0
        for previous, previous_route in contributions:
            shared = (plan.canonical(route.expression) in {plan.canonical(node) for node in plan.nodes(previous_route.expression)}
                      or plan.canonical(previous_route.expression) in {plan.canonical(node) for node in plan.nodes(route.expression)})
            text_overlap = "text" in plan.engines(route.expression) and "text" in plan.engines(previous_route.expression)
            if (shared or text_overlap) and np.any(np.any(removed != 0, axis=1) & np.any(previous != 0, axis=1)):
                details["outcome"] = "held"
                evidence["reasons"].append("overlapping_removal_targets")
                return None, details
        contributions.append((removed, route))
    for removed, _ in contributions:
        output -= removed
    if contributions:
        details["outcome"] = "removed"
    return output, details


def _open_parents(workspace, kind: str, pending: list) -> tuple[dict, dict]:
    """親を測って選ぶ音（語彙に無い言葉・``parent="auto"`` の語彙の音）ごとに、その言葉の音が最も聞こえる親
    （候補の中から）を選ぶ。語彙の音でどの親にも証拠が無ければ、系統で決まる既定の親のまま（選ばない）。"""
    concepts = {atom.concept.id: atom.concept for _, request in pending if request.scope is None
                for atom in request.atoms if plan.measured(atom.concept)}
    if not concepts:
        return {}, {}
    candidates = plan.candidate_parents(kind)
    workspace.prepare(candidates)
    probabilities = workspace.frame_probabilities([(parent, concept.prompt) for parent in candidates
                                                   for concept in concepts.values()])
    chosen, evidence = {}, {}
    for cid, concept in concepts.items():
        scored = [(verify.frame_mass(probabilities[(plan.canonical(parent), concept.prompt)]), parent)
                  for parent in candidates]
        best = max(scored, key=lambda item: item[0])
        evidence[cid] = {plan.canonical(parent): round(score, 3) for score, parent in scored}
        if best[0] > 0.0 or cid.startswith("open:"):
            chosen[cid] = best[1]
    return chosen, evidence


def _route_frames(workspace, routes: dict) -> dict[int | tuple[int, int], verify.Frames]:
    """言葉で分離する経路の出力と親で、要求の言葉の時刻の証拠を測る（言葉が複数なら各時刻の最大）。"""
    import numpy as np

    wanted = {index: route for index, route in routes.items()
              if route.prompts and route.representation == "extracted" and "text" in plan.engines(route.expression)}
    items = [(node, prompt) for route in wanted.values() for node in (route.expression, route.parent)
             for prompt in route.prompts]
    if not items:
        return {}
    probabilities = workspace.frame_probabilities(items)
    out = {}
    for index, route in wanted.items():
        def combined(node):
            rows = [probabilities[(plan.canonical(node), prompt)] for prompt in route.prompts]
            length = min(len(row) for row in rows)
            return np.max(np.stack([row[:length] for row in rows]), axis=0)

        out[index] = verify.Frames(output=combined(route.expression), parent=combined(route.parent))
    return out

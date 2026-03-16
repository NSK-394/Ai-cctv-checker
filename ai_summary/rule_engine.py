"""
ai_summary/rule_engine.py

Generates human-readable scene descriptions from a structured snapshot dict
without any external API calls. Used as the primary summary source when no
OpenAI API key is configured, and as a fallback when LLM calls fail.
"""

from __future__ import annotations

# ── Constants ──────────────────────────────────────────────────────────────────
# Indefinite article lookup for objects starting with a vowel sound
_VOWEL_STARTS: frozenset[str] = frozenset({"a", "e", "i", "o", "u"})


def _article(word: str) -> str:
    """Return ``'an'`` or ``'a'`` based on the first letter of *word*.

    Args:
        word: The noun to precede with an article.

    Returns:
        ``"an"`` if *word* starts with a vowel letter, otherwise ``"a"``.
    """
    return "an" if word and word[0].lower() in _VOWEL_STARTS else "a"


def _person_phrase(count: int) -> str:
    """Build a grammatically correct person-count phrase.

    Args:
        count: Number of people detected.

    Returns:
        e.g. ``"No people"``, ``"1 person"``, ``"3 people"``.
    """
    if count == 0:
        return "No people"
    if count == 1:
        return "1 person"
    return f"{count} people"


def _object_list_phrase(objects: list[str]) -> str:
    """Convert a list of object labels into a natural English enumeration.

    Args:
        objects: List of object class names, e.g. ``["laptop", "chair"]``.

    Returns:
        A natural-language string, e.g. ``"a laptop and a chair"``.
    """
    if not objects:
        return ""
    if len(objects) == 1:
        obj = objects[0]
        return f"{_article(obj)} {obj}"
    parts = [f"{_article(o)} {o}" for o in objects]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def generate_rule_based_summary(snapshot: dict) -> str:
    """Build a concise, factual English description from a scene snapshot.

    Handles grammar for person count, object lists, and activity flags.

    Args:
        snapshot: A dict produced by
            :meth:`~detection.tracker.SceneTracker.get_scene_snapshot`.

    Returns:
        A single-to-two-sentence human-readable description of the scene.
    """
    person_count: int = snapshot.get("person_count", 0)
    phone_detected: bool = snapshot.get("phone_detected", False)
    laptop_detected: bool = snapshot.get("laptop_detected", False)
    group_activity: bool = snapshot.get("group_activity", False)
    objects: list[str] = snapshot.get("object_list", [])

    # ── Base sentence ──────────────────────────────────────────────────────────
    if person_count == 0:
        base = "The room appears to be empty."
    elif person_count == 1:
        base = "One person is present in the room."
    else:
        base = f"{person_count} people are in the room."

    # ── Activity annotation ────────────────────────────────────────────────────
    activity_parts: list[str] = []

    if group_activity:
        activity_parts.append("This looks like a group activity")

    if laptop_detected and phone_detected:
        activity_parts.append("A laptop and a phone are in use")
    elif laptop_detected:
        activity_parts.append("A laptop is in use")
    elif phone_detected:
        activity_parts.append("Someone is using a phone")

    # ── Compose final summary ──────────────────────────────────────────────────
    sentences = [base]

    if activity_parts:
        sentences.append(". ".join(activity_parts) + ".")

    if not (laptop_detected or phone_detected) and objects:
        obj_phrase = _object_list_phrase(objects[:3])  # Cap at 3 for brevity
        sentences.append(f"Visible objects include {obj_phrase}.")

    return " ".join(sentences)

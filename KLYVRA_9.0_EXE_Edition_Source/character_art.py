"""Original clothed RPG character direction; structured text, not an identity model."""
ART_REVISION = "cel_rpg_2026_12_v10"
VIEWS = {
    "front": "front view, facing viewer",
    "threequarter": "three-quarter view",
    "side": "side profile, facing left",
    "back": "rear view, facing away",
}
POSES = {
    "neutral": "relaxed standing, separated feet",
    "alert": "balanced ready stance, bent elbows, stable footing",
    "seated": "seated, both feet visible",
}
VIEW_UA = {"спереду":"front", "три-чверті":"threequarter", "збоку":"side", "ззаду":"back"}
POSE_UA = {"стоячи":"neutral", "бойова":"alert", "сидячи":"seated"}

# Short enough for the two CLIP encoders; never add frontal face instructions to a rear view.
STYLE_CORE = "warm ink outlines, flat colors, two-tone cel shading"
STYLE_DETAIL = "coherent hair locks, graphic highlights, compact adult proportions, medieval fantasy textiles"
FACE_DETAIL = "expressive eyes, clear face"
CLOTHING = "adult, opaque costume, medieval fantasy"
PROPORTION_CORE = "compact adult, slightly larger head, shorter legs"

def validate_direction(view=None, pose=None):
    if view is not None and (not isinstance(view,str) or view not in VIEWS):
        raise ValueError("Unknown character view")
    if pose is not None and (not isinstance(pose,str) or pose not in POSES):
        raise ValueError("Unknown character pose")

def direction_text(view=None, pose=None):
    validate_direction(view, pose)
    return ", ".join(t for t in (VIEWS.get(view), POSES.get(pose)) if t)

def art_checklist(view=None, pose=None):
    validate_direction(view, pose)
    return {
        "contours_and_cel_shading": None,
        "adult_proportions_and_joints": None,
        "compact_body_proportions": None,
        "fantasy_costume_design": None,
        "hands_and_footwear": None,
        "limb_count_and_joint_alignment": None,
        "complete_head_and_feet_in_frame": None,
        "single_subject_no_inset_or_panel": None,
        "face_readability": None if view != "back" else "not_visible",
        "hair_and_costume": None,
        "requested_view_and_pose": None,
        "original_design": None,
        "status": "pending_human_review",
    }

# Parameters only for the nine fixed original costume profiles. Higher steps
# trade time for a candidate; acceptance still requires separate art review.
PROFILE_QUALITY = {"balanced": (24, 30), "detail": (36, 40)}

def profile_steps(quality, draft=False):
    if quality not in PROFILE_QUALITY:
        raise ValueError("Невідомий режим профілю")
    return PROFILE_QUALITY[quality][int(bool(draft))]

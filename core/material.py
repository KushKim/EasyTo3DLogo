"""Material presets and parameter resolution for logo surfaces."""

from __future__ import annotations


MATERIAL_PRESETS = [
    ("원본 / 기존", "original"),
    ("Chrome", "chrome"),
    ("Gold", "gold"),
    ("Silver", "silver"),
    ("Dark Metal", "dark_metal"),
    ("Brushed Metal", "brushed_metal"),
    ("Matte", "matte"),
    ("Glossy Plastic", "glossy_plastic"),
    ("Glass", "glass"),
    ("Holographic", "holographic"),
    ("Neon", "neon"),
    ("사용자 지정", "custom"),
]


PRESET_VALUES = {
    "original": {
        "base_color": None,
        "metallic": 0.0,
        "roughness": 0.55,
        "specular": 0.35,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 0,
        "style": 0,
    },
    "chrome": {
        "base_color": (232, 236, 242),
        "metallic": 1.0,
        "roughness": 0.06,
        "specular": 1.0,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 0,
    },
    "gold": {
        "base_color": (212, 175, 55),
        "metallic": 1.0,
        "roughness": 0.18,
        "specular": 0.95,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 0,
    },
    "silver": {
        "base_color": (196, 202, 212),
        "metallic": 1.0,
        "roughness": 0.22,
        "specular": 0.9,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 0,
    },
    "dark_metal": {
        "base_color": (56, 60, 72),
        "metallic": 0.92,
        "roughness": 0.34,
        "specular": 0.7,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 0,
    },
    "brushed_metal": {
        "base_color": (168, 172, 180),
        "metallic": 0.88,
        "roughness": 0.42,
        "specular": 0.75,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 1,
    },
    "matte": {
        "base_color": (210, 210, 214),
        "metallic": 0.0,
        "roughness": 0.86,
        "specular": 0.18,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 0,
    },
    "glossy_plastic": {
        "base_color": (220, 48, 64),
        "metallic": 0.04,
        "roughness": 0.16,
        "specular": 0.85,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 0,
    },
    "glass": {
        "base_color": (186, 220, 232),
        "metallic": 0.0,
        "roughness": 0.05,
        "specular": 1.0,
        "emission": 0.0,
        "opacity": 0.38,
        "pbr": 1,
        "style": 2,
    },
    "holographic": {
        "base_color": (180, 120, 255),
        "metallic": 0.65,
        "roughness": 0.12,
        "specular": 1.0,
        "emission": 0.18,
        "opacity": 0.92,
        "pbr": 1,
        "style": 3,
    },
    "neon": {
        "base_color": (40, 255, 196),
        "metallic": 0.0,
        "roughness": 0.28,
        "specular": 0.4,
        "emission": 0.55,
        "opacity": 1.0,
        "pbr": 1,
        "style": 4,
    },
    "custom": {
        "base_color": (180, 184, 196),
        "metallic": 0.35,
        "roughness": 0.4,
        "specular": 0.55,
        "emission": 0.0,
        "opacity": 1.0,
        "pbr": 1,
        "style": 0,
    },
}


def resolve_material(settings: dict, region: str, fallback_color: tuple[float, float, float]) -> dict:
    """Resolve one surface material from UI settings.

    region is 'front', 'side', or 'bevel'.
    fallback_color is linear 0-1 RGB used by original/auto modes.
    """
    preset = str(settings.get(f"{region}_material", "original" if region == "front" else "custom"))
    values = dict(PRESET_VALUES.get(preset, PRESET_VALUES["custom"]))

    if preset == "original":
        color = fallback_color
        pbr = 0 if region == "front" else 1
        metallic = float(settings.get(f"{region}_metallic", 0.15 if region != "front" else 0.0))
        roughness = float(settings.get(f"{region}_roughness", 0.55))
    elif preset == "custom":
        custom = settings.get(f"{region}_color", None)
        if custom is None:
            color = fallback_color
        else:
            color = tuple(float(v) / 255.0 for v in custom)
        pbr = 1
        metallic = float(settings.get(f"{region}_metallic", values["metallic"]))
        roughness = float(settings.get(f"{region}_roughness", values["roughness"]))
    else:
        base = values["base_color"] or (255, 255, 255)
        color = tuple(float(v) / 255.0 for v in base)
        pbr = int(values["pbr"])
        metallic = float(settings.get(f"{region}_metallic", values["metallic"]))
        roughness = float(settings.get(f"{region}_roughness", values["roughness"]))

    # Existing side shininess still influences roughness when the user has not
    # moved the dedicated roughness control away from the default mapping.
    if region == "side" and preset == "original" and "side_shininess" in settings:
        shininess = float(settings.get("side_shininess", 35.0)) / 100.0
        roughness = max(0.04, 1.0 - shininess * 0.85)

    return {
        "color": color,
        "metallic": min(1.0, max(0.0, metallic)),
        "roughness": min(1.0, max(0.04, roughness)),
        "specular": float(values["specular"]),
        "emission": float(settings.get(f"{region}_emission", values["emission"])),
        "opacity": float(settings.get(f"{region}_opacity", values["opacity"])),
        "pbr": pbr,
        "style": int(values["style"]),
    }

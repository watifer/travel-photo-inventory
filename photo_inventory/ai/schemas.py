"""JSON Schemas used for Gemini structured output."""

VISION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "photos": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "photo_id": {"type": "string"},
                    "vision_notes": {"type": "string"},
                },
                "required": ["photo_id", "vision_notes"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["photos"],
    "additionalProperties": False,
}

STORYBOARD_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scene_order": {"type": "integer"},
                    "photo_id": {"type": "string"},
                    "caption": {"type": "string"},
                    "duration_s": {"type": "number"},
                    "uncertain": {"type": "boolean"},
                    "facts_used": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["scene_order", "photo_id", "caption", "duration_s", "uncertain", "facts_used"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "scenes"],
    "additionalProperties": False,
}

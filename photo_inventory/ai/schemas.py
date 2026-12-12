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

STORY_CONCEPTS_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {"type": "array", "items": {"type": "string"}},
        "concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "working_title": {"type": "string"},
                    "narrative_approach": {"type": "string"},
                },
                "required": ["id", "working_title", "narrative_approach"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["questions", "concepts"],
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
                    "scene_type": {"type": "string", "enum": ["photo", "title_card", "video"]},
                    "photo_id": {"type": ["string", "null"]},
                    "caption": {"type": "string", "minLength": 0},
                    "duration_s": {"type": "number"},
                    "clip_start_s": {"type": "number"},
                    "clip_end_s": {"type": "number"},
                    "video_audio": {"type": "string", "enum": ["muted"]},
                    "scene_ref": {"type": "string"},
                    "uncertain": {"type": "boolean"},
                    "warnings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": {"type": "string", "enum": ["caption", "facts_used", "photo_id", "duration_s", "scene_order"]},
                                "message": {"type": "string", "maxLength": 240},
                            },
                            "required": ["field", "message"],
                            "additionalProperties": False,
                        },
                    },
                    "facts_used": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["scene_order", "photo_id"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "scenes"],
    "additionalProperties": False,
}

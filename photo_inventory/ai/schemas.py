"""JSON Schemas used for Gemini structured output."""

VISION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "photos": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "alias": {"type": "string"},
                    "vision_notes": {"type": "string"},
                },
                "required": ["alias", "vision_notes"],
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
                    "beats": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 5,
                        "items": {
                            "type": "object",
                            "properties": {
                                "beat_index": {"type": "integer", "minimum": 1, "maximum": 5},
                                "title": {"type": "string", "minLength": 1, "maxLength": 80},
                                "summary": {"type": "string", "minLength": 1, "maxLength": 240},
                                "moment_ids": {"type": "array", "items": {"type": "string"}},
                                "anchor_photo_ids": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}},
                            },
                            "required": ["beat_index", "title", "summary", "moment_ids", "anchor_photo_ids"],
                            "additionalProperties": False,
                            "propertyOrdering": ["beat_index", "title", "summary", "moment_ids", "anchor_photo_ids"],
                        },
                    },
                },
                "required": ["id", "working_title", "narrative_approach", "beats"],
                "additionalProperties": False,
                "propertyOrdering": ["id", "working_title", "narrative_approach", "beats"],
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
        "story_plan": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "beat_index": {"type": "integer", "minimum": 1, "maximum": 5},
                    "title": {"type": "string", "minLength": 1, "maxLength": 80},
                    "moment_ids": {"type": "array", "items": {"type": "string"}},
                    "note": {"type": "string", "maxLength": 300},
                },
                "required": ["beat_index", "title", "moment_ids", "note"],
                "additionalProperties": False,
                "propertyOrdering": ["beat_index", "title", "moment_ids", "note"],
            },
        },
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scene_order": {"type": "integer"},
                    "scene_type": {"type": "string", "enum": ["photo", "title_card", "video"]},
                    "beat_index": {"type": "integer", "minimum": 1, "maximum": 5},
                    "photo_id": {"type": ["string", "null"]},
                    "caption": {"type": "string", "minLength": 0},
                    "duration_s": {"type": "number"},
                    "clip_start_s": {"type": "number"},
                    "clip_end_s": {"type": "number"},
                    "video_audio": {"type": "string", "enum": ["muted"]},
                    # Stage 4C: short timed comments, meaningful only on scene_type == "video".
                    "comments": {
                        "type": "array",
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "properties": {
                                "at_s": {"type": "number"},
                                "text": {"type": "string", "maxLength": 300},
                            },
                            "required": ["at_s", "text"],
                            "additionalProperties": False,
                            "propertyOrdering": ["at_s", "text"],
                        },
                    },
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
                    "facts_used": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["scene_order", "photo_id"],
                "additionalProperties": False,
                "propertyOrdering": ["scene_order", "scene_type", "beat_index", "photo_id", "caption", "duration_s", "clip_start_s", "clip_end_s", "video_audio", "comments", "scene_ref", "uncertain", "warnings", "facts_used"],
            },
        },
    },
    "required": ["title", "scenes"],
    "additionalProperties": False,
    # Gemini JSON Schema uses the API spelling propertyOrdering (camelCase).
    # Ordering improves generation stability; it does not establish story logic.
    "propertyOrdering": ["title", "story_plan", "scenes"],
}

# Targeted scene patch: only the caption/timing/fact fields of the scenes the user named.
STORYBOARD_PATCH_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scene_order": {"type": "integer"},
                    "caption": {"type": "string"},
                    "duration_s": {"type": "number"},
                    "uncertain": {"type": "boolean"},
                    "facts_used": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["scene_order", "caption", "duration_s", "uncertain", "facts_used"],
                "propertyOrdering": ["scene_order", "caption", "duration_s", "uncertain", "facts_used"],
            },
        },
    },
    "required": ["scenes"],
    "propertyOrdering": ["scenes"],
}

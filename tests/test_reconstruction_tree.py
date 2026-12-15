from inspection.reconstruction import (
    apply_feature_answers,
    build_feature_tree,
    build_review_questions,
    tree_to_feature_spec,
)


def test_feature_tree_is_stable_and_questions_missing_dimensions():
    tree = build_feature_tree({
        "part_class": "PRISMATIC",
        "unit": "mm",
        "features": [{"type": "base_block", "length": 100, "width": 50, "thickness": None}],
    })
    assert tree["features"][0]["id"] == "feature_001"
    assert tree["features"][0]["missing_fields"] == ["thickness"]
    questions = build_review_questions(tree)
    assert questions[0]["feature_ref"] == "feature_001"
    assert questions[0]["fields"][0]["key"] == "thickness"


def test_answers_edit_tree_without_changing_operation_order():
    tree = build_feature_tree({
        "part_class": "PRISMATIC",
        "features": [
            {"type": "base_block", "length": 100, "width": 50, "thickness": 10},
            {"type": "hole", "diameter": 8, "position": [20, 20]},
        ],
    })
    updated = apply_feature_answers(tree, [{
        "feature_ref": "feature_002",
        "action": "edit",
        "values": {"position": [25, 20]},
    }])
    assert updated["operation_order"] == ["feature_001", "feature_002"]
    assert updated["features"][1]["position"] == [25, 20]
    assert tree_to_feature_spec(updated)["features"][1]["position"] == [25, 20]


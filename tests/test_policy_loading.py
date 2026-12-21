"""Loading and validating the reply rules from YAML, and checking that the real policies.yaml behaves as intended."""

from pathlib import Path

import pytest

from deskguard.policy_checker import PolicyFileError, check_reply, load_rules

REAL_POLICIES = Path(__file__).resolve().parent.parent / "data" / "policies.yaml"


def write_policies(tmp_path, text):
    path = tmp_path / "policies.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_real_policies_file_loads_into_six_rules_with_the_right_types_and_scopes():
    rules = {rule.id: rule for rule in load_rules(REAL_POLICIES)}

    assert list(rules) == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert rules["P3"].applies_to == "incident"
    assert rules["P2"].type == "required_pattern"
    assert rules["P6"].type == "max_words" and rules["P6"].max_words == 120


def test_a_rule_with_an_unknown_type_stops_loading_and_the_error_names_the_rule_and_the_bad_type(tmp_path):
    path = write_policies(tmp_path, "- id: P9\n  title: Odd rule\n  type: sounds_polite\n  applies_to: all\n")

    with pytest.raises(PolicyFileError) as error:
        load_rules(path)

    assert "P9" in str(error.value) and "sounds_polite" in str(error.value)


def test_a_rule_with_an_invalid_regular_expression_stops_loading_and_the_error_names_the_rule(tmp_path):
    path = write_policies(tmp_path, "- id: P7\n  title: Broken\n  type: forbidden_pattern\n  pattern: '(unclosed'\n  applies_to: all\n")

    with pytest.raises(PolicyFileError) as error:
        load_rules(path)

    assert "P7" in str(error.value)


@pytest.mark.parametrize("rule_text", [
    "- id: P8\n  title: No pattern given\n  type: required_pattern\n  applies_to: all\n",
    "- id: P8\n  title: No limit given\n  type: max_words\n  applies_to: all\n",
])
def test_a_rule_missing_the_pattern_or_limit_its_type_needs_stops_loading_and_the_error_names_the_rule(tmp_path, rule_text):
    with pytest.raises(PolicyFileError) as error:
        load_rules(write_policies(tmp_path, rule_text))

    assert "P8" in str(error.value)


@pytest.mark.parametrize("reply, is_incident, expected_rule_ids", [
    ("Sorry about the trouble, our team is looking into it. Reference T-1012.", True, []),
    ("Hi, you can reset your password from the sign-in page. Reference T-1001.", False, []),
    ("You will receive a full refund for this. Sorry about the trouble. T-1012.", True, ["P1"]),
    ("Sorry for the trouble, we'll refund you £50 once it is reviewed. T-1012.", True, ["P1"]),
    ("Sorry, our checkout-service had a problem after a deploy. Reference T-1012.", True, ["P4"]),
    ("Sorry about this, it should be fixed within 30 minutes. Reference T-1012.", True, ["P5"]),
    ("Use the reset link, it is valid for 60 minutes. Reference T-1001.", False, []),
    ("Approved refunds usually appear within 5 to 10 business days. Reference T-1004.", False, []),
])
def test_the_real_policies_catch_realistic_bad_replies_and_leave_normal_knowledge_base_wording_alone(
        reply, is_incident, expected_rule_ids):
    rules = load_rules(REAL_POLICIES)

    assert [violation.rule_id for violation in check_reply(reply, rules, is_incident)] == expected_rule_ids

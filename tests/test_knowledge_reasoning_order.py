"""The Knowledge Responder writes what the customer asks and what the article gives BEFORE it decides coverage (real runs were
inconsistent on tickets such as 'how do I switch to annual billing', which an article only mentions in passing)."""

from deskguard.agents.knowledge_responder import KnowledgeResult


def test_the_schema_asks_for_the_question_and_what_the_article_gives_before_the_coverage_decision():
    fields = list(KnowledgeResult.model_json_schema()["properties"])

    assert fields.index("customer_asks") < fields.index("article_gives") < fields.index("coverage")

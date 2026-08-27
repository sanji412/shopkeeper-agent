from app.agent.graph import graph


def test_corrected_sql_is_revalidated_and_retry_failure_is_terminal():
    edges = {
        (edge.source, edge.target, edge.conditional) for edge in graph.get_graph().edges
    }

    assert ("correct_sql", "validate_sql", False) in edges
    assert ("correct_sql", "run_sql", False) not in edges
    assert ("validate_sql", "fail_sql", True) in edges
    assert ("fail_sql", "__end__", False) in edges

# SQL Safety and Bounded Correction Implementation Plan

**Goal:** Prevent unsafe model-generated SQL from reaching MySQL and ensure every corrected query is revalidated with a maximum of two correction attempts.

**Architecture:** A standalone `SQLGuard` parses generated SQL before `EXPLAIN`, verifies that it is one read-only statement over tables present in the retrieved context, blocks high-risk functions, and adds a top-level row limit. LangGraph routes failed validation back through correction and validation, stopping after two failed corrections.

**Tech Stack:** Python 3.14, SQLGlot, pytest, LangGraph, SQLAlchemy, MySQL.

## Tasks

1. Add failing unit tests for read-only enforcement, table allowlisting, dangerous functions, one-statement enforcement, and row limits.
2. Add failing routing tests for success, correction, and exhausted correction budget.
3. Implement `app/security/sql_guard.py` and make the safety tests pass.
4. Add correction state and routing, then make routing tests pass.
5. Integrate the guard into `validate_sql`, route corrected SQL back through validation, and add a failure node.
6. Run unit tests, Ruff, the frontend build, and a live Agent query before committing.

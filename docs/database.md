# Database

PostgreSQL is used for application persistence. SQLAlchemy manages the schema and sessions.

Tables:
- transactions
- predictions
- model_versions
- audit_logs

The application can start for model-only smoke tests without a live database when `REQUIRE_DATABASE=false`.
For Docker/prod, use `REQUIRE_DATABASE=true` so persistence failures are surfaced.

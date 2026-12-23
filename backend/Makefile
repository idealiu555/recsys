.PHONY: test launch-api run-offline-pipeline ingest-to-redis index-movies-to-elasticsearch ingest-data-to-database

test:
	uv run --extra dev python -m pytest

launch-api:
	uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

run-offline-pipeline:
	uv run python -m offline.pipeline

ingest-to-redis:
	uv run python -m offline.pipeline --steps ingest

index-movies-to-elasticsearch:
	uv run scripts/index_movies_elasticsearch.py --recreate-index

ingest-data-to-database:
	uv run scripts/ingest_data_to_database.py --reset --create-test-user

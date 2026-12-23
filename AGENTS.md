# Repository Guidelines

## Project Structure

- `backend/app/` contains the FastAPI application and HTTP endpoints.
- `backend/offline/` prepares samples, trains PyTorch models, populates Redis, and deploys checkpoints. `backend/online/` handles cold start, retrieval, ranking, and reranking.
- `backend/recsys/` shares feature encoding and models across training and inference. Register new rankers in `recsys/models/registry.py` and test both paths.
- `frontend/src/` contains Vue views, reusable components, Pinia stores, and styles in `assets/`. Keep HTTP calls in `services/api.js`.
- `synthetic/` generates sample data and posters. See `synthetic/README.md` for instructions.

## Local Development

Copy `.env.example` to `.env` at the repository root. Set `FUNREC_RAW_DATA_PATH` and `FUNREC_PROCESSED_DATA_PATH` to absolute paths. Keep local settings, datasets, and checkpoints out of Git.

Run `docker compose up --build` from the root to build and start the stack. Follow `README.md` for initial data loading. The backend target `make ingest-data-to-database` resets the database.

For separate development servers, start PostgreSQL, Redis, and Elasticsearch with `docker compose up -d postgres redis elasticsearch`.

- In `backend/`, run `make launch-api` for Uvicorn with reload on port 8000. Run `make run-offline-pipeline` to process data, train, populate Redis, and deploy models.
- In `frontend/`, run `npm ci` to install locked dependencies, `npm run dev` to start Vite, and `npm run build` to verify the production build.

## Coding Style

Use four spaces, snake_case functions and modules, and PascalCase classes in Python. Check changed files with `uvx ruff check` and format with `uvx ruff format --line-length 100`. In Vue, use two spaces, PascalCase filenames such as `MovieDetail.vue`, and camelCase JavaScript identifiers.

## Testing

Run `make test` in `backend/` for pytest and pytest-asyncio. Name files `tests/test_*.py` and functions `test_*`. Reuse fixtures in `tests/conftest.py`. Add regression tests for behavior changes, especially history ordering, watched-item filtering, and ranker selection. No coverage percentage is enforced.

## Commits and Pull Requests

Follow the existing imperative commit style, e.g., `Align offline and online history ordering`. Describe the behavior change, link relevant issues, and list checks run. Include screenshots for UI changes and flag any required retraining or reindexing.

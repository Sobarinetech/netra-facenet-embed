# Netra InceptionResnetV1 API

FastAPI service exposing consent-based face embedding and embedding comparison endpoints.

- `GET /health`
- `POST /embed` with Bearer authentication
- `POST /compare` with Bearer authentication

The API key is supplied only through the runtime environment as `API_KEY`.

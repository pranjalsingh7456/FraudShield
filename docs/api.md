# API

`GET /health` — service/model/database status.

`GET /model-info` — model metadata and real training metrics when available.

`POST /predict` — score a PaySim-compatible transaction.

`GET /predictions?limit=50&risk=HIGH` — stored prediction history.

`GET /analytics` — database-backed summary and model metadata.

from __future__ import annotations

from database.connection import Base, get_engine
import database.models  # noqa: F401 - registers models


def initialize_database() -> None:
    engine = get_engine()
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    initialize_database()
    print("Database tables created.")

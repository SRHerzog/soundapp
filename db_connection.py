"""Database connection module for PostgreSQL."""

import psycopg2
from psycopg2 import pool
from typing import Optional


class DatabaseConnection:
    """Manages PostgreSQL database connections."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        database: str = "soundapp_db",
        user: str = "soundapp",
        password: str = "soundapp_password",
    ):
        """
        Initialize database connection parameters.

        Args:
            host: Database host
            port: Database port
            database: Database name
            user: Database user
            password: Database password
        """
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        self._connection: Optional[psycopg2.extensions.connection] = None

    def connect(self) -> psycopg2.extensions.connection:
        """
        Establish a connection to the database.

        Returns:
            Database connection object
        """
        if self._connection is None or self._connection.closed:
            self._connection = psycopg2.connect(
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password,
            )
        return self._connection

    def get_connection(self) -> psycopg2.extensions.connection:
        """
        Get the current connection or create a new one.

        Returns:
            Database connection object
        """
        return self.connect()

    def close(self):
        """Close the database connection."""
        if self._connection and not self._connection.closed:
            self._connection.close()

    def __enter__(self):
        """Context manager entry."""
        return self.connect()

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def get_db_connection(**kwargs) -> psycopg2.extensions.connection:
    """
    Get a database connection with optional custom parameters.

    Args:
        **kwargs: Connection parameters (host, port, database, user, password)

    Returns:
        Database connection object
    """
    db = DatabaseConnection(**kwargs)
    return db.connect()

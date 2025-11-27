"""One-time script to create the 'features' table in the database."""

import sys
from db_connection import get_db_connection


def create_features_table():
    """Create the features table with UUID primary key and float array column."""

    # SQL to create the table
    create_table_sql = """
    CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

    CREATE TABLE IF NOT EXISTS features (
        id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
        fv REAL[]
    );
    """

    try:
        # Get database connection
        conn = get_db_connection()
        cursor = conn.cursor()

        # Execute the CREATE TABLE statement
        cursor.execute(create_table_sql)

        # Commit the transaction
        conn.commit()

        print("✓ Successfully created 'features' table")
        print("  - Column 'id': UUID (primary key, auto-generated)")
        print("  - Column 'fv': REAL[] (array of floats)")

        # Close cursor and connection
        cursor.close()
        conn.close()

        return True

    except Exception as e:
        print(f"✗ Error creating table: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    success = create_features_table()
    sys.exit(0 if success else 1)

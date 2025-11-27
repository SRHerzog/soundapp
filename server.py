#!/usr/bin/env python3
"""Flask HTTP server for accessing feature vectors from the database."""

from flask import Flask, jsonify, request
import psycopg2.extras
from db_connection import get_db_connection

app = Flask(__name__)


@app.route('/features', methods=['GET'])
def get_features():
    """
    GET endpoint to retrieve all feature vectors from the database.

    Returns:
        JSON response containing all features with id, fv (feature vector), and tag
    """
    try:
        # Get database connection
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # Query all features
        cursor.execute("SELECT id, fv, tag FROM features ORDER BY tag, id")
        features = cursor.fetchall()

        # Close cursor and connection
        cursor.close()
        conn.close()

        # Convert UUID objects to strings for JSON serialization
        for feature in features:
            feature['id'] = str(feature['id'])

        return jsonify({
            'success': True,
            'count': len(features),
            'features': features
        }), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/features/count', methods=['GET'])
def get_features_count():
    """
    GET endpoint to retrieve the count of features grouped by tag.

    Returns:
        JSON response with counts per tag
    """
    try:
        # Get database connection
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # Query feature counts by tag
        cursor.execute("""
            SELECT tag, COUNT(*) as count
            FROM features
            GROUP BY tag
            ORDER BY tag
        """)
        counts = cursor.fetchall()

        # Close cursor and connection
        cursor.close()
        conn.close()

        return jsonify({
            'success': True,
            'counts': counts
        }), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/features/<tag>', methods=['GET'])
def get_features_by_tag(tag):
    """
    GET endpoint to retrieve feature vectors filtered by tag.

    Args:
        tag: The tag to filter by (e.g., 'trumpet', 'saxophone')

    Returns:
        JSON response containing features with the specified tag
    """
    try:
        # Get database connection
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # Query features by tag
        cursor.execute("SELECT id, fv, tag FROM features WHERE tag = %s ORDER BY id", (tag,))
        features = cursor.fetchall()

        # Close cursor and connection
        cursor.close()
        conn.close()

        # Convert UUID objects to strings for JSON serialization
        for feature in features:
            feature['id'] = str(feature['id'])

        return jsonify({
            'success': True,
            'tag': tag,
            'count': len(features),
            'features': features
        }), 200

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'success': True,
        'status': 'healthy'
    }), 200


if __name__ == '__main__':
    print("Starting Flask server...")
    print("Available endpoints:")
    print("  GET /features         - Get all features")
    print("  GET /features/count   - Get feature counts by tag")
    print("  GET /features/<tag>   - Get features by tag")
    print("  GET /health           - Health check")
    print()
    app.run(host='0.0.0.0', port=5000, debug=True)

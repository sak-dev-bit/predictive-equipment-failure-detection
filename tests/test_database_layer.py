import sqlite3
import math
import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_in_memory_db():
    """Sets up an isolated, fast in-memory SQLite database for testing."""
    logger.info("Initializing in-memory SQLite database.")
    return sqlite3.connect(":memory:")

def create_table(conn):
    """Creates the inference_logs schema and optimization index programmatically."""
    logger.info("Creating inference_logs schema.")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE inference_logs (
            engine_id INTEGER,
            cycle INTEGER,
            predicted_rul FLOAT,
            failure_probability FLOAT,
            timestamp TEXT,
            PRIMARY KEY (engine_id, cycle)
        )
    ''')
    
    # Bonus: Add index on engine_id for query optimization
    logger.info("Creating index on engine_id.")
    cursor.execute('''CREATE INDEX idx_engine_id ON inference_logs(engine_id)''')
    conn.commit()

def insert_mock_data(conn):
    """Inserts strictly deterministic mock inference data for 5 different engine cases."""
    logger.info("Inserting deterministic mock data.")
    cursor = conn.cursor()
    
    timestamp = "2026-06-01T10:00:00Z"
    
    # Engine 1: Healthy (High RUL, Low failure prob)
    # Engine 2: Nearing failure (RUL ~20, prob ~0.6)
    # Engine 3: Critical (RUL <= 10, prob > 0.8)
    # Engine 4: Fluctuating predictions
    # Engine 5: Edge case (exact boundary values RUL = 10, prob = 0.8)
    
    mock_data = [
        # engine_id, cycle, predicted_rul, failure_probability, timestamp
        (1, 1, 150.0, 0.05, timestamp),
        (1, 2, 149.0, 0.06, timestamp),
        (2, 100, 20.0, 0.60, timestamp),
        (2, 101, 19.0, 0.65, timestamp),
        (3, 200, 9.0, 0.90, timestamp),
        (3, 201, 8.0, 0.95, timestamp),
        (4, 50, 45.0, 0.40, timestamp),
        (4, 51, 60.0, 0.20, timestamp), # Fluctuating
        (5, 10, 10.0, 0.80, timestamp),
        (5, 11, 10.0, 0.80, timestamp)  # Edge case steady
    ]
    
    query = '''
        INSERT INTO inference_logs (engine_id, cycle, predicted_rul, failure_probability, timestamp)
        VALUES (?, ?, ?, ?, ?)
    '''
    cursor.executemany(query, mock_data)
    conn.commit()

def test_crud_operations(conn):
    """Tests basic CREATE, READ, UPDATE, and DELETE operations."""
    logger.info("--- Starting CRUD Operations Validation ---")
    cursor = conn.cursor()
    
    # CREATE Validation (handled by mock data insertion, we assert row count)
    cursor.execute("SELECT COUNT(*) FROM inference_logs")
    row_count = cursor.fetchone()[0]
    assert row_count == 10, f"Expected 10 rows, found {row_count}."
    logger.info("CREATE validation passed.")
    
    # READ Validation
    cursor.execute("SELECT predicted_rul, failure_probability FROM inference_logs WHERE engine_id=1 AND cycle=1")
    row = cursor.fetchone()
    assert row is not None, "Failed to read existing record."
    assert math.isclose(row[0], 150.0, rel_tol=1e-5), "Read predicted_rul mismatch."
    assert math.isclose(row[1], 0.05, rel_tol=1e-5), "Read failure_probability mismatch."
    logger.info("READ validation passed.")
    
    # UPDATE Validation
    cursor.execute("UPDATE inference_logs SET predicted_rul = 145.0 WHERE engine_id=1 AND cycle=1")
    conn.commit()
    cursor.execute("SELECT predicted_rul FROM inference_logs WHERE engine_id=1 AND cycle=1")
    updated_rul = cursor.fetchone()[0]
    assert math.isclose(updated_rul, 145.0, rel_tol=1e-5), f"UPDATE failed. Expected 145.0, got {updated_rul}."
    logger.info("UPDATE validation passed.")
    
    # DELETE Validation
    cursor.execute("DELETE FROM inference_logs WHERE engine_id=4")
    conn.commit()
    cursor.execute("SELECT COUNT(*) FROM inference_logs WHERE engine_id=4")
    deleted_count = cursor.fetchone()[0]
    assert deleted_count == 0, "DELETE failed. Engine 4 records still exist."
    logger.info("DELETE validation passed.")
    
    # Re-insert engine 4 and restore engine 1 to original state for analytical queries
    cursor.execute("UPDATE inference_logs SET predicted_rul = 150.0 WHERE engine_id=1 AND cycle=1")
    cursor.executemany('''
        INSERT INTO inference_logs (engine_id, cycle, predicted_rul, failure_probability, timestamp)
        VALUES (?, ?, ?, ?, ?)
    ''', [
        (4, 50, 45.0, 0.40, "2026-06-01T10:00:00Z"),
        (4, 51, 60.0, 0.20, "2026-06-01T10:00:00Z")
    ])
    conn.commit()

def test_analytical_queries(conn):
    """Executes and strictly validates 3 core analytical queries."""
    logger.info("--- Starting Analytical Query Validation ---")
    cursor = conn.cursor()
    
    # Query 1: Engines Failing Within 10 Cycles (RUL <= 10)
    # Expected: Engine 3 (9, 8), Engine 5 (10, 10).
    start_time = time.time()
    cursor.execute('''
        SELECT engine_id
        FROM inference_logs
        WHERE predicted_rul <= 10
        GROUP BY engine_id
        ORDER BY engine_id
    ''')
    q1_results = [row[0] for row in cursor.fetchall()]
    elapsed_time = time.time() - start_time
    assert elapsed_time < 1.0, f"Query 1 execution too slow: {elapsed_time:.4f}s"
    assert q1_results == [3, 5], f"Query 1 Failed. Expected [3, 5], got {q1_results}."
    logger.info("Query 1 (Engines failing <= 10 cycles) passed.")
    
    # Query 2: Average RUL per Engine
    # Expected Averages:
    # Eng 1: (150+149)/2 = 149.5
    # Eng 2: (20+19)/2 = 19.5
    # Eng 3: (9+8)/2 = 8.5
    # Eng 4: (45+60)/2 = 52.5
    # Eng 5: (10+10)/2 = 10.0
    expected_avgs = {1: 149.5, 2: 19.5, 3: 8.5, 4: 52.5, 5: 10.0}
    start_time = time.time()
    cursor.execute('''
        SELECT engine_id, AVG(predicted_rul)
        FROM inference_logs
        GROUP BY engine_id
    ''')
    q2_results = {row[0]: row[1] for row in cursor.fetchall()}
    elapsed_time = time.time() - start_time
    assert elapsed_time < 1.0, f"Query 2 execution too slow: {elapsed_time:.4f}s"
    
    for eid, expected_avg in expected_avgs.items():
        assert eid in q2_results, f"Engine {eid} missing in Query 2 results."
        assert math.isclose(q2_results[eid], expected_avg, rel_tol=1e-5), \
            f"Query 2 Failed for Engine {eid}. Expected {expected_avg}, got {q2_results[eid]}."
    logger.info("Query 2 (Average RUL per engine) passed.")
    
    # Query 3: High-Risk Engines (failure_probability > 0.8)
    # Expected: Engine 3 (0.90, 0.95)
    # Engine 5 is EXACTLY 0.80, so > 0.8 should NOT include Engine 5.
    start_time = time.time()
    cursor.execute('''
        SELECT engine_id
        FROM inference_logs
        WHERE failure_probability > 0.8
        GROUP BY engine_id
        ORDER BY engine_id
    ''')
    q3_results = [row[0] for row in cursor.fetchall()]
    elapsed_time = time.time() - start_time
    assert elapsed_time < 1.0, f"Query 3 execution too slow: {elapsed_time:.4f}s"
    assert q3_results == [3], f"Query 3 Failed. Expected [3], got {q3_results}."
    logger.info("Query 3 (High-Risk Engines) passed.")

def test_edge_cases(conn):
    """Bonus: Test empty table behavior and NULL handling."""
    logger.info("--- Starting Edge Case Validation ---")
    cursor = conn.cursor()
    
    # Create empty table
    cursor.execute("CREATE TABLE empty_table (id INT, val FLOAT)")
    cursor.execute("SELECT AVG(val) FROM empty_table")
    avg_result = cursor.fetchone()[0]
    assert avg_result is None, "Empty table AVG should return None."
    
    # NULL handling
    cursor.execute("INSERT INTO inference_logs (engine_id, cycle, predicted_rul, failure_probability, timestamp) VALUES (6, 1, NULL, NULL, '2026-06-01T10:00:00Z')")
    conn.commit()
    
    # Query missing RUL should ignore the NULL in AVG
    cursor.execute("SELECT AVG(predicted_rul) FROM inference_logs WHERE engine_id=6")
    avg_null = cursor.fetchone()[0]
    assert avg_null is None, f"NULL handling failed. Expected None, got {avg_null}."
    logger.info("Edge cases (Empty table, NULL handling) passed.")

if __name__ == "__main__":
    logger.info("=== Starting Database & Analytics QA Suite ===")
    try:
        conn = setup_in_memory_db()
        create_table(conn)
        insert_mock_data(conn)
        
        test_crud_operations(conn)
        test_analytical_queries(conn)
        test_edge_cases(conn)
        
        logger.info("=== All Database QA tests passed successfully! ===")
    except AssertionError as e:
        logger.error(f"Test Failed - Assertion Error: {e}")
        raise
    except Exception as e:
        logger.error(f"Test Failed - Unexpected Error: {e}")
        raise
    finally:
        if 'conn' in locals():
            conn.close()

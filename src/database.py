import sqlite3
import logging

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, db_path="inference.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS inference_logs (
                engine_id INTEGER,
                cycle INTEGER,
                predicted_rul FLOAT,
                failure_probability FLOAT,
                timestamp TEXT,
                PRIMARY KEY (engine_id, cycle)
            )
        ''')
        cursor.execute('''CREATE INDEX IF NOT EXISTS idx_engine_id ON inference_logs(engine_id)''')
        self.conn.commit()

    def insert_log(self, engine_id, cycle, predicted_rul, failure_probability, timestamp):
        cursor = self.conn.cursor()
        try:
            cursor.execute('''
                INSERT INTO inference_logs (engine_id, cycle, predicted_rul, failure_probability, timestamp)
                VALUES (?, ?, ?, ?, ?)
            ''', (engine_id, cycle, predicted_rul, failure_probability, timestamp))
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            logger.warning(f"Record for engine {engine_id} cycle {cycle} already exists.")
            return False

    def fetch_all(self):
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM inference_logs")
        return cursor.fetchall()
        
    def get_failing_engines(self, threshold=10):
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT engine_id
            FROM inference_logs
            WHERE predicted_rul <= ?
            GROUP BY engine_id
            ORDER BY engine_id
        ''', (threshold,))
        return [row[0] for row in cursor.fetchall()]

    def get_high_risk_engines(self, threshold=0.8):
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT engine_id
            FROM inference_logs
            WHERE failure_probability > ?
            GROUP BY engine_id
            ORDER BY engine_id
        ''', (threshold,))
        return [row[0] for row in cursor.fetchall()]

    def get_average_rul(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT engine_id, AVG(predicted_rul)
            FROM inference_logs
            GROUP BY engine_id
        ''')
        return {row[0]: row[1] for row in cursor.fetchall()}
        
    def close(self):
        self.conn.close()

import sqlite3
import json
from datetime import datetime

DATABASE_NAME = "pushparaksha.db"


def create_table():

    conn = sqlite3.connect(DATABASE_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS flower_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            flower_type TEXT NOT NULL,
            health_status TEXT NOT NULL,
            defect_percent REAL,
            grade TEXT,
            health_confidence REAL,
            disease_prediction TEXT,
            disease_confidence REAL,
            disease_result TEXT,
            guidance TEXT,
            language TEXT,
            analysis_date TEXT
        )
    """)

    # Add new columns if an older database already exists
    existing = {
        row[1] for row in cursor.execute(
            "PRAGMA table_info(flower_analysis)"
        ).fetchall()
    }

    new_columns = {
        "health_confidence": "REAL",
        "disease_prediction": "TEXT",
        "disease_confidence": "REAL",
        "disease_result": "TEXT",
        "guidance": "TEXT"
    }

    for column, data_type in new_columns.items():
        if column not in existing:
            cursor.execute(
                f"ALTER TABLE flower_analysis ADD COLUMN "
                f"{column} {data_type}"
            )

    conn.commit()
    conn.close()


def save_analysis(
    flower_type,
    health_status,
    defect_percent=None,
    grade=None,
    language="kn",
    health_confidence=None,
    disease_prediction=None,
    disease_confidence=None,
    disease_result=None,
    guidance=None
):

    conn = sqlite3.connect(DATABASE_NAME)

    analysis_date = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    if isinstance(guidance, (dict, list)):
        guidance = json.dumps(guidance, ensure_ascii=False)

    conn.execute("""
        INSERT INTO flower_analysis (
            flower_type,
            health_status,
            defect_percent,
            grade,
            health_confidence,
            disease_prediction,
            disease_confidence,
            disease_result,
            guidance,
            language,
            analysis_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        flower_type,
        health_status,
        defect_percent,
        grade,
        health_confidence,
        disease_prediction,
        disease_confidence,
        disease_result,
        guidance,
        language,
        analysis_date
    ))

    conn.commit()
    conn.close()


def get_all_analyses():

    conn = sqlite3.connect(DATABASE_NAME)

    records = conn.execute("""
        SELECT * FROM flower_analysis
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    return records


def get_analysis_by_id(analysis_id):

    conn = sqlite3.connect(DATABASE_NAME)

    record = conn.execute("""
        SELECT * FROM flower_analysis
        WHERE id = ?
    """, (analysis_id,)).fetchone()

    conn.close()

    return record
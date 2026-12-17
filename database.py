
import sqlite3
import os
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "visionsakhi.db")


def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = get_db_connection()

    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'Screening Staff',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_code TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            contact TEXT,
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS screenings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            user_id INTEGER,
            original_image TEXT NOT NULL,
            dr_grade TEXT NOT NULL,
            dr_grade_number INTEGER NOT NULL,
            dr_score REAL,
            edema_class INTEGER,
            edema_score REAL,
            ma_overlay TEXT,
            he_overlay TEXT,
            review_status TEXT DEFAULT 'Pending Review',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(id),
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        
        CREATE INDEX IF NOT EXISTS idx_screenings_patient
        ON screenings(patient_id);

        CREATE INDEX IF NOT EXISTS idx_screenings_date
        ON screenings(created_at);
    """)

    conn.commit()
    conn.close()


def create_user(full_name, email, password, role="Screening Staff"):
    conn = get_db_connection()

    try:
        password_hash = generate_password_hash(password)

        conn.execute(
            """INSERT INTO users
               (full_name, email, password_hash, role)
               VALUES (?, ?, ?, ?)""",
            (full_name, email.lower().strip(), password_hash, role)
        )

        conn.commit()
        return True

    except sqlite3.IntegrityError:
        return False

    finally:
        conn.close()


def verify_user(email, password):
    conn = get_db_connection()

    user = conn.execute(
        "SELECT * FROM users WHERE email = ?",
        (email.lower().strip(),)
    ).fetchone()

    conn.close()

    if user and check_password_hash(user["password_hash"], password):
        return dict(user)

    return None


if __name__ == "__main__":
    init_db()
    print("VisionSakhi AI database initialized successfully!")

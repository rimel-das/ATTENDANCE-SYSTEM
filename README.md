# Attendance System – Real-Time Face Recognition

This project is a real-time Face Recognition Attendance System built using Python, Flask, and OpenCV. It allows users to register their facial data through a webcam and automatically marks attendance after verifying identity.

I built this project to combine computer vision with a practical web-based application. The goal was to create something that is simple to run locally, secure by default, and structured cleanly enough to extend in the future.

---

## What This Project Does

* Registers users with facial data through a webcam
* Generates and stores face embeddings securely
* Recognizes faces in real time
* Logs attendance with date and time
* Prevents duplicate attendance entries for the same day
* Provides a dashboard with attendance insights
* Allows exporting attendance records as CSV files

---

## Tech Stack

### Backend

* Python 3.8+
* Flask
* Flask-Login (authentication & session handling)
* Flask-SQLAlchemy
* SQLite

### Computer Vision

* OpenCV (face detection)
* `face_recognition` / OpenFace (embedding-based matching)

### Frontend

* HTML
* CSS
* Vanilla JavaScript
* Chart.js (for attendance visualization)

---

## How It Works

1. A user registers by capturing their face through the webcam.
2. The system extracts facial embeddings and stores them in the database.
3. During attendance, the webcam feed is compared with stored embeddings.
4. If a match is found, attendance is recorded automatically.
5. Admin users can view reports and export data when needed.

The system includes duplicate prevention logic to ensure attendance is only recorded once per day per user.

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rimel-das/ATTENDANCE-SYSTEM.git
cd ATTENDANCE-SYSTEM
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**Mac/Linux**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## Security Considerations

* Role-based access control for admin routes
* Input sanitization to reduce XSS risks
* Session-based authentication using Flask-Login
* Duplicate entry prevention
* Basic rate limiting logic to prevent misuse

---

## Possible Improvements

* Cloud deployment
* Docker support
* API documentation
* Performance optimization for larger datasets
* Multi-role user management

---

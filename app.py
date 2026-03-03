import os
import io
import csv
import traceback
import logging
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from flask import Flask, render_template, request, jsonify, send_file, session, redirect, make_response
from flask_sqlalchemy import SQLAlchemy
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, date, timezone, timedelta
import base64
from sklearn.metrics.pairwise import cosine_similarity
from functools import wraps
import html
import re

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__, instance_relative_config=True, template_folder='.', static_folder='.', static_url_path='')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attendance.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.secret_key = os.environ.get('SECRET_KEY', os.urandom(24).hex())

# Ensure instance path exists
os.makedirs(app.instance_path, exist_ok=True)
db = SQLAlchemy(app)

# Rate Limiter
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

# Database Models
class User(db.Model):
    """Admin user for authentication"""
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    roll_number = db.Column(db.String(50), unique=True, nullable=False)
    face_embedding = db.Column(db.PickleType, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('student.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    student = db.relationship('Student', backref=db.backref('attendances', lazy=True))

# ============= INPUT VALIDATION & SANITIZATION =============
def sanitize_input(text):
    """Sanitize input to prevent XSS attacks"""
    if not text:
        return ""
    # Remove HTML/script tags
    text = html.escape(text)
    # Allow only alphanumeric, spaces, hyphens, dots, and apostrophes
    text = re.sub(r'[^a-zA-Z0-9\s\-\.\']', '', text)
    text = text.strip()
    return text

def validate_name(name):
    """Validate student name"""
    if not name or len(name) < 2:
        return False, "Name must be at least 2 characters"
    if len(name) > 100:
        return False, "Name must be less than 100 characters"
    # Must have at least one letter
    if not re.search(r'[a-zA-Z]', name):
        return False, "Name must contain at least one letter"
    return True, ""

def validate_roll_number(roll_number):
    """Validate roll number format"""
    if not roll_number or len(roll_number) < 1:
        return False, "Roll number is required"
    if len(roll_number) > 50:
        return False, "Roll number must be less than 50 characters"
    return True, ""

def check_duplicate_face(embedding, threshold=0.65):
    """
    Check if a similar face already exists in database
    Returns: (duplicate_found, matching_student, similarity_score)
    """
    students = Student.query.all()
    for student in students:
        stored_embedding = student.face_embedding
        similarity = cosine_similarity(embedding.reshape(1, -1), stored_embedding.reshape(1, -1))[0][0]
        logger.debug(f"Duplicate check - {student.name}: {similarity:.4f}")
        if similarity > threshold:
            return True, student, similarity
    return False, None, 0

def login_required(f):
    """Decorator to require authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            if request.is_json or request.method == 'POST':
                return jsonify({"status": "error", "message": "Authentication required. Please log in."}), 401
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated_function

# ============= INITIALIZE AI COMPONENTS =============
logger.info("Initializing AI Components...")

face_detection = None

# Skip MediaPipe - use Haar Cascade as primary
logger.info("Loading Haar Cascade as primary face detector...")
face_detection = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_detection.empty():
    logger.error("Could not load Haar Cascade!")
else:
    logger.info("Haar Cascade loaded successfully")

# Load ResNet50 for feature extraction (lazy loading)
base_model = None

def get_base_model():
    global base_model
    if base_model is None:
        logger.info("Loading ResNet50 model (first run may be slow)...")
        base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    return base_model

def get_embedding(face_img):
    model = get_base_model()
    face_img = cv2.resize(face_img, (224, 224))
    x = image.img_to_array(face_img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    embedding = model.predict(x, verbose=0)
    return embedding.flatten()

def detect_and_crop_face(frame):
    """
    Detect and crop face from frame using Haar Cascade
    Validates: Single face present, reasonable size
    """
    if frame is None:
        logger.error("Frame is None")
        return None, None
    
    if frame.size == 0:
        logger.error("Frame is empty")
        return None, None
    
    h, w = frame.shape[:2]
    logger.debug(f"Frame shape: {w}x{h}")
    
    try:
        logger.debug("Attempting Haar Cascade detection...")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Try different scale factors for better detection
        for scale_factor in [1.05, 1.1, 1.15, 1.2]:
            faces = face_detection.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=3,
                minSize=(30, 30),
                maxSize=(frame.shape[1], frame.shape[0])
            )
            
            if len(faces) > 0:
                logger.debug(f"Haar Cascade found {len(faces)} face(s) with scale {scale_factor}")
                
                # VALIDATION: Ensure SINGLE face detected
                if len(faces) > 1:
                    logger.warning(f"Multiple faces detected ({len(faces)}), rejecting")
                    return None, None
                
                (x, y, bw, bh) = faces[0]
                
                # VALIDATION: Check face size (not too small, not too large)
                face_area = bw * bh
                frame_area = w * h
                area_ratio = face_area / frame_area
                
                if area_ratio < 0.01:
                    logger.debug(f"Face too small (area ratio: {area_ratio:.4f})")
                    continue
                if area_ratio > 0.8:
                    logger.debug(f"Face too large (area ratio: {area_ratio:.4f})")
                    continue
                
                logger.debug(f"Face size validation passed (area ratio: {area_ratio:.4f})")
                
                # Add padding to include more of the face
                padding = 0.15
                x_padded = max(0, int(x - bw * padding))
                y_padded = max(0, int(y - bh * padding))
                bw_padded = min(bw + int(bw * padding * 2), w - x_padded)
                bh_padded = min(bh + int(bh * padding * 2), h - y_padded)
                
                logger.debug(f"Face crop: ({x_padded}, {y_padded}, {bw_padded}x{bh_padded})")
                return frame[y_padded:y_padded+bh_padded, x_padded:x_padded+bw_padded], (x_padded, y_padded, bw_padded, bh_padded)
        
        logger.debug("Haar Cascade: No faces detected with any scale factor")
    except Exception as e:
        logger.error(f"Haar Cascade error: {e}")
        traceback.print_exc()
    
    logger.info("No face detected in frame")
    return None, None

# Debug endpoint removed for security

@app.route('/')
def index():
    return render_template('index.html')

# CSS served automatically via static_folder='.' configuration

# ============= AUTHENTICATION ROUTES =============
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.json
        username = data.get('username')
        password = data.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            return jsonify({"status": "success", "message": "Login successful"})
        else:
            return jsonify({"status": "error", "message": "Invalid credentials"}), 401
    
    return render_template('login.html')

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({"status": "success", "message": "Logged out"})

@app.route('/check_setup')
def check_setup():
    """Check if initial admin setup is needed"""
    admin_exists = User.query.first() is not None
    return jsonify({"admin_exists": admin_exists})

@app.route('/register_admin', methods=['POST'])
def register_admin():
    """Create initial admin user (should only be callable once)"""
    data = request.json
    username = data.get('username', '').strip()
    password = data.get('password', '')
    admin_key = data.get('admin_key', '')
    
    # Check if admin already exists
    if User.query.first():
        return jsonify({"status": "error", "message": "Admin already exists"}), 403
    
    # Validate inputs
    if not username or len(username) < 3:
        return jsonify({"status": "error", "message": "Username must be at least 3 characters"}), 400
    
    if len(password) < 6:
        return jsonify({"status": "error", "message": "Password must be at least 6 characters"}), 400
    
    # Simple security check
    if admin_key != "ADMIN_SETUP_KEY":
        return jsonify({"status": "error", "message": "Invalid setup key"}), 403
    
    try:
        user = User(username=username)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        logger.info(f"Admin account '{username}' created successfully")
        return jsonify({"status": "success", "message": "Admin account created successfully!"})
    except Exception as e:
        db.session.rollback()
        logger.error(f"Failed to create admin: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/register_page')
@login_required
def register_page():
    return render_template('register.html')

@app.route('/attendance_page')
@login_required
def attendance_page():
    return render_template('attendance.html')

@app.route('/report')
@login_required
def report():
    """Attendance report with pagination"""
    date_str = request.args.get('date', date.today().isoformat())
    page = request.args.get('page', 1, type=int)
    per_page = 25
    
    try:
        target_date = datetime.strptime(date_str, '%Y-%m-%d').date()
    except ValueError:
        target_date = date.today()
        date_str = target_date.isoformat()
    
    # Query with pagination
    paginated = Attendance.query.join(Student).filter(
        db.func.date(Attendance.timestamp) == target_date
    ).order_by(Attendance.timestamp.desc()).paginate(page=page, per_page=per_page)
    
    records = paginated.items
    total_pages = paginated.pages
    total_count = paginated.total
    
    return render_template('report.html', 
                         records=records, 
                         date_str=date_str,
                         current_page=page,
                         total_pages=total_pages,
                         total_count=total_count)

@app.route('/stats')
def get_stats():
    """Return dashboard statistics"""
    try:
        # Total registered students
        total_students = Student.query.count()
        
        # Today's attendance count
        today = date.today()
        today_attendance = Attendance.query.filter(
            db.func.date(Attendance.timestamp) == today
        ).count()
        
        # Attendance rate (today's attendance / total students)
        if total_students > 0:
            attendance_rate = (today_attendance / total_students) * 100
        else:
            attendance_rate = 0
        
        return jsonify({
            "total_students": total_students,
            "today_attendance": today_attendance,
            "attendance_rate": round(attendance_rate, 1)
        })
    except Exception as e:
        logger.error(f"Error fetching stats: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/stats/chart')
def get_chart_data():
    """Return daily and weekly attendance data for charts"""
    try:
        today = date.today()
        total_students = Student.query.count()

        # Daily data: last 7 days
        daily = []
        for i in range(6, -1, -1):
            d = today - timedelta(days=i)
            count = Attendance.query.filter(
                db.func.date(Attendance.timestamp) == d
            ).count()
            daily.append({
                "date": d.strftime('%b %d'),
                "count": count,
                "rate": round((count / total_students) * 100, 1) if total_students > 0 else 0
            })

        # Weekly data: last 4 weeks
        weekly = []
        for i in range(3, -1, -1):
            week_end = today - timedelta(days=today.weekday()) - timedelta(weeks=i) + timedelta(days=6)
            week_start = week_end - timedelta(days=6)
            if week_end > today:
                week_end = today
            count = Attendance.query.filter(
                db.func.date(Attendance.timestamp) >= week_start,
                db.func.date(Attendance.timestamp) <= week_end
            ).count()
            weekly.append({
                "week": f"{week_start.strftime('%b %d')}-{week_end.strftime('%d')}",
                "count": count
            })

        return jsonify({"daily": daily, "weekly": weekly})
    except Exception as e:
        logger.error(f"Error fetching chart data: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/register', methods=['POST'])
@limiter.limit("10 per minute")
@login_required
def register_student():
    data = request.json
    name = data.get('name', '').strip()
    roll_number = data.get('roll_number', '').strip()
    image_data = data.get('image')

    logger.info("Registration request received")

    # Input validation
    if not name or not roll_number or not image_data:
        logger.warning("Registration: Missing required data")
        return jsonify({"status": "error", "message": "Missing required fields"}), 400
    
    # Sanitize inputs
    name = sanitize_input(name)
    roll_number = sanitize_input(roll_number)
    
    # Validate name
    valid, msg = validate_name(name)
    if not valid:
        logger.warning(f"Name validation failed: {msg}")
        return jsonify({"status": "error", "message": msg}), 400
    
    # Validate roll number
    valid, msg = validate_roll_number(roll_number)
    if not valid:
        logger.warning(f"Roll number validation failed: {msg}")
        return jsonify({"status": "error", "message": msg}), 400
    
    logger.info(f"Registering student: {name} ({roll_number})")

    try:
        logger.debug(f"Image data size: {len(image_data) / 1024:.2f} KB")
        
        # Decode base64 image
        if "," in image_data:
            header, encoded = image_data.split(",", 1)
            logger.debug(f"Image header: {header[:50]}...")
        else:
            encoded = image_data
            logger.debug("No data URI header found")
        
        nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            logger.warning("Registration: Invalid image format")
            return jsonify({"status": "error", "message": "Invalid image format"}), 400
        
        logger.debug(f"Frame decoded: {frame.shape[1]}x{frame.shape[0]} pixels")
        
        # Detect face
        logger.debug("Starting face detection...")
        face_img, bbox = detect_and_crop_face(frame)
        
        if face_img is not None:
            logger.debug(f"Face detected, size: {face_img.shape[1]}x{face_img.shape[0]}")
            
            # Generate embedding
            logger.debug("Generating face embedding...")
            embedding = get_embedding(face_img)
            logger.debug(f"Embedding generated: shape {embedding.shape}")
            
            # Check for duplicate roll number
            existing_student = Student.query.filter_by(roll_number=roll_number).first()
            if existing_student:
                logger.info(f"Duplicate roll number: {roll_number}")
                return jsonify({"status": "error", "message": f"Roll number {roll_number} already exists"}), 400
            
            # Check for duplicate face (NEW SECURITY FEATURE)
            logger.debug("Checking for duplicate face...")
            duplicate_found, duplicate_student, similarity = check_duplicate_face(embedding, threshold=0.65)
            if duplicate_found:
                logger.warning(f"Duplicate face detected: matched {duplicate_student.name} ({duplicate_student.roll_number}), similarity={similarity:.4f}")
                return jsonify({
                    "status": "error",
                    "message": f"This face is already registered as {duplicate_student.name}. Cannot register duplicate faces."
                }), 400
            logger.debug("No duplicate face found")
            
            # Save to database
            new_student = Student(name=name, roll_number=roll_number, face_embedding=embedding)
            db.session.add(new_student)
            db.session.commit()
            
            logger.info(f"Student '{name}' registered successfully (ID: {new_student.id})")
            return jsonify({"status": "success", "message": f"✅ {name} registered successfully!"})
        else:
            logger.info("Registration failed: no face detected")
            return jsonify({"status": "error", "message": "No face detected. Please ensure your face is clearly visible."}), 400
            
    except Exception as e:
        logger.error(f"Registration error: {type(e).__name__}: {str(e)}")
        traceback.print_exc()
        db.session.rollback()
        return jsonify({"status": "error", "message": "An internal error occurred. Please try again."}), 500

@app.route('/mark_attendance', methods=['POST'])
@limiter.limit("30 per minute")
@login_required
def mark_attendance():
    data = request.json
    image_data = data.get('image')

    logger.info("Attendance marking request received")

    if not image_data:
        logger.warning("Attendance: No image data provided")
        return jsonify({"status": "error", "message": "No image data"}), 400

    try:
        logger.debug(f"Image data size: {len(image_data) / 1024:.2f} KB")
        
        # Decode base64 image
        if "," in image_data:
            header, encoded = image_data.split(",", 1)
        else:
            encoded = image_data
        
        nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            logger.warning("Attendance: Invalid image format")
            return jsonify({"status": "error", "message": "Invalid image format"}), 400
        
        logger.debug(f"Frame decoded: {frame.shape[1]}x{frame.shape[0]} pixels")
        
        # Detect face
        logger.debug("Starting face detection...")
        face_img, bbox = detect_and_crop_face(frame)
        
        if face_img is not None:
            logger.debug(f"Face detected, size: {face_img.shape[1]}x{face_img.shape[0]}")
            
            # Generate embedding
            logger.debug("Generating face embedding...")
            current_embedding = get_embedding(face_img)
            logger.debug(f"Embedding generated: shape {current_embedding.shape}")
            
            # Match against database
            logger.debug("Searching for matching students...")
            students = Student.query.all()
            logger.debug(f"Database has {len(students)} registered students")
            
            best_match = None
            highest_similarity = 0
            threshold = 0.55

            for student in students:
                stored_embedding = student.face_embedding
                similarity = cosine_similarity(current_embedding.reshape(1, -1), stored_embedding.reshape(1, -1))[0][0]
                logger.debug(f"  {student.name} ({student.roll_number}): {similarity:.4f}")
                
                if similarity > highest_similarity:
                    highest_similarity = similarity
                    best_match = student

            logger.info(f"Best match: {best_match.name if best_match else 'None'} (similarity={highest_similarity:.4f}, threshold={threshold})")

            if best_match and highest_similarity > threshold:
                logger.info(f"Face matched to {best_match.name}")
                
                # Check for duplicate attendance (IMPROVED)
                today = date.today()
                existing_attendance = Attendance.query.filter(
                    Attendance.student_id == best_match.id,
                    db.func.date(Attendance.timestamp) == today
                ).first()
                
                if existing_attendance:
                    time_diff = (datetime.now(timezone.utc) - existing_attendance.timestamp.replace(tzinfo=timezone.utc)).total_seconds() / 60
                    if time_diff < 2:  # Only block if within 2 minutes (debounce)
                        logger.info(f"Attendance already marked for {best_match.name} today ({time_diff:.1f}m ago)")
                        return jsonify({
                            "status": "info",
                            "message": f"✓ Attendance already marked for {best_match.name} today at {existing_attendance.timestamp.strftime('%H:%M:%S')}"
                        })
                
                # Record attendance
                new_attendance = Attendance(student_id=best_match.id)
                db.session.add(new_attendance)
                db.session.commit()
                
                logger.info(f"Attendance marked for {best_match.name} at {new_attendance.timestamp}")
                return jsonify({
                    "status": "success",
                    "message": f"✅ Attendance marked for {best_match.name}!",
                    "student_name": best_match.name,
                    "timestamp": new_attendance.timestamp.isoformat()
                })
            else:
                logger.info(f"No student matched (best: {highest_similarity:.4f}, threshold: {threshold})")
                return jsonify({"status": "error", "message": "Face not recognized. Please try again."}), 400
        else:
            logger.info("Attendance failed: no face detected")
            return jsonify({"status": "error", "message": "No face detected. Please ensure your face is clearly visible."}), 400
            
    except Exception as e:
        logger.error(f"Attendance error: {type(e).__name__}: {str(e)}")
        traceback.print_exc()
        db.session.rollback()
        return jsonify({"status": "error", "message": "An internal error occurred. Please try again."}), 500

# ============= STUDENT MANAGEMENT =============
@app.route('/students', methods=['GET'])
@login_required
def list_students():
    """Return list of all registered students"""
    try:
        students = Student.query.order_by(Student.created_at.desc()).all()
        return jsonify({
            "students": [{
                "id": s.id,
                "name": s.name,
                "roll_number": s.roll_number,
                "created_at": s.created_at.strftime('%Y-%m-%d %H:%M') if s.created_at else "N/A"
            } for s in students]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/delete_student/<int:student_id>', methods=['DELETE'])
@login_required
def delete_student(student_id):
    """Delete a student and their attendance records"""
    try:
        student = db.session.get(Student, student_id)
        if not student:
            return jsonify({"status": "error", "message": "Student not found"}), 404
        
        # Delete attendance records first
        Attendance.query.filter_by(student_id=student_id).delete()
        db.session.delete(student)
        db.session.commit()
        
        return jsonify({"status": "success", "message": f"{student.name} deleted successfully"})
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/update_face/<int:student_id>', methods=['PUT'])
@login_required
def update_face(student_id):
    """Re-capture face data for an existing student"""
    try:
        student = db.session.get(Student, student_id)
        if not student:
            return jsonify({"status": "error", "message": "Student not found"}), 404

        data = request.json
        image_data = data.get('image')
        if not image_data:
            return jsonify({"status": "error", "message": "No image data"}), 400

        # Decode image
        if "," in image_data:
            _, encoded = image_data.split(",", 1)
        else:
            encoded = image_data

        nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"status": "error", "message": "Invalid image format"}), 400

        # Detect face
        face_img, bbox = detect_and_crop_face(frame)
        if face_img is None:
            return jsonify({"status": "error", "message": "No face detected. Please ensure your face is clearly visible."}), 400

        # Generate new embedding
        new_embedding = get_embedding(face_img)

        # Check the new face doesn't match a DIFFERENT student
        students = Student.query.filter(Student.id != student_id).all()
        for other in students:
            similarity = cosine_similarity(
                new_embedding.reshape(1, -1),
                other.face_embedding.reshape(1, -1)
            )[0][0]
            if similarity > 0.65:
                logger.warning(f"Re-capture rejected: face matches {other.name} (similarity={similarity:.4f})")
                return jsonify({
                    "status": "error",
                    "message": f"This face matches another student ({other.name}). Please use the correct face."
                }), 400

        # Update embedding
        student.face_embedding = new_embedding
        db.session.commit()
        logger.info(f"Face data updated for {student.name} (ID: {student_id})")

        return jsonify({"status": "success", "message": f"Face data updated for {student.name}!"})
    except Exception as e:
        db.session.rollback()
        logger.error(f"Update face error: {e}")
        return jsonify({"status": "error", "message": "An error occurred. Please try again."}), 500

# ============= CSV EXPORT =============
@app.route('/export_csv')
@login_required
def export_csv():
    """Export attendance records as CSV"""
    date_str = request.args.get('date', date.today().isoformat())
    try:
        target_date = datetime.strptime(date_str, '%Y-%m-%d').date()
    except ValueError:
        target_date = date.today()
        date_str = target_date.isoformat()
    
    records = Attendance.query.join(Student).filter(
        db.func.date(Attendance.timestamp) == target_date
    ).order_by(Attendance.timestamp.desc()).all()
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Student Name', 'Roll Number', 'Date', 'Time'])
    for record in records:
        writer.writerow([
            record.student.name,
            record.student.roll_number,
            record.timestamp.strftime('%Y-%m-%d'),
            record.timestamp.strftime('%H:%M:%S')
        ])
    
    response = make_response(output.getvalue())
    response.headers['Content-Type'] = 'text/csv'
    response.headers['Content-Disposition'] = f'attachment; filename=attendance_{date_str}.csv'
    return response

if __name__ == '__main__':
    logger.info("Starting Attendance App...")
    with app.app_context():
        logger.info("Initializing database...")
        db.create_all()
        logger.info("Database ready!")
    logger.info("Starting Flask development server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)

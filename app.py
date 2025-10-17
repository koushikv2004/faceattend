from flask import Flask, render_template, request, redirect, url_for, flash, session
import logging
from logging.handlers import RotatingFileHandler
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import os
import cv2
import numpy as np
from cv2 import face
from cv2.face import LBPHFaceRecognizer_create
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///attendance.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Configure logging
handler = RotatingFileHandler('app.log', maxBytes=10000, backupCount=1)
handler.setFormatter(logging.Formatter('%(message)s'))
handler.setLevel(logging.INFO)
app.logger.addHandler(handler)

# Add simple console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter('%(message)s'))
app.logger.addHandler(console_handler)
app.logger.setLevel(logging.INFO)

db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    register_number = db.Column(db.String(20), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    face_encoding = db.Column(db.PickleType, nullable=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    method = db.Column(db.String(20), nullable=False)  # 'face' or 'manual'

# Create database tables
with app.app_context():
    db.create_all()

# Login required decorator
def login_required(f):
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    decorated_function.__name__ = f.__name__
    return decorated_function

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        register_number = request.form.get('register_number')
        password = request.form.get('password')
        
        user = User.query.filter_by(register_number=register_number).first()
        if user and user.check_password(password):
            session['user_id'] = user.id
            return redirect(url_for('dashboard'))
        flash('Invalid credentials')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        register_number = request.form.get('register_number')
        name = request.form.get('name')
        password = request.form.get('password')
        
        # Check if user already exists
        if User.query.filter_by(register_number=register_number).first():
            flash('Register number already exists')
            return redirect(url_for('register'))
        
        # Create new user
        new_user = User(register_number=register_number, name=name)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/dashboard')
@login_required
def dashboard():
    user = User.query.get(session['user_id'])
    
    # Calculate attendance statistics
    total_days = 30  # Assuming a month of attendance tracking
    present_days = Attendance.query.filter_by(user_id=user.id).count()
    attendance_percentage = round((present_days / total_days) * 100) if total_days > 0 else 0
    
    return render_template('dashboard.html', 
                          user=user,
                          total_days=total_days,
                          present_days=present_days,
                          attendance_percentage=attendance_percentage)

@app.route('/register-face', methods=['GET', 'POST'])
@login_required
def register_face():
    return render_template('register_face.html')

@app.route('/save-face', methods=['POST'])
@login_required
def save_face():
    if 'image' not in request.files:
        return {'success': False, 'message': 'No image provided'}

    image_file = request.files['image']
    image_array = cv2.imdecode(np.frombuffer(image_file.read(), np.uint8), cv2.IMREAD_COLOR)
    rgb_image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    
    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) != 1:
        return {'success': False, 'message': 'Please ensure exactly one face is visible'}
    
    (x, y, w, h) = faces[0]
    face_roi = gray_image[y:y+h, x:x+w]
    
    user = User.query.get(session['user_id'])
    
    # Prepare training data with consistent sizing
    face_resized = cv2.resize(face_roi, (100, 100))
    
    # Initialize recognizer with existing data
    recognizer = LBPHFaceRecognizer_create()
    labels = []
    faces = []
    
    try:
        # Load existing model if available
        if os.path.exists('trained_faces.yml'):
            recognizer.read('trained_faces.yml')
        
        # Collect existing training data
        users_with_faces = User.query.filter(User.face_encoding != None).all()
        for u in users_with_faces:
            labels.append(u.id)  # Use database ID as permanent label
            faces.append(cv2.resize(u.face_encoding, (100, 100)))
        
        # Add new face with user ID as label
        labels.append(user.id)
        faces.append(face_resized)
        
        # Retrain with updated data
        recognizer.update(faces, np.array(labels))
        recognizer.save('trained_faces.yml')
    except Exception as e:
        return {'success': False, 'message': f'Training error: {str(e)}'}
    
    # Store resized face encoding
    user.face_encoding = face_resized
    
    # Store face encoding
    user.face_encoding = face_roi
    
    # Update face registration status
    user.face_registered = True
    db.session.commit()
    
    return {'success': True, 'message': 'Face registered successfully'}

@app.route('/mark-attendance', methods=['GET', 'POST'])
@login_required
def mark_attendance():
    if request.method == 'POST':
        user_id = session.get('user_id')
        if user_id:
            new_attendance = Attendance(user_id=user_id, method='face')
            db.session.add(new_attendance)
            db.session.commit()
            return redirect(url_for('dashboard'))
    return render_template('mark_attendance.html')

@app.route('/verify-face', methods=['POST'])
@login_required
def verify_face():
    # Define confidence threshold for face recognition - higher threshold means more lenient matching
    confidence_threshold = 80  # Increased threshold for better recognition

    if 'image' not in request.files:
        return {'success': False, 'message': 'No image provided'}, 400

    image_file = request.files['image']
    if not image_file or image_file.filename == '':
        return {'success': False, 'message': 'No selected file'}, 400

    allowed_extensions = {'png', 'jpg', 'jpeg'}
    if '.' not in image_file.filename or \
       image_file.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
        return {'success': False, 'message': 'Invalid file type'}, 400

    image_array = cv2.imdecode(np.frombuffer(image_file.read(), np.uint8), cv2.IMREAD_COLOR)
    if image_array is None:
        return {'success': False, 'message': 'Invalid image data'}, 400

    # Enhance image preprocessing
    rgb_image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    # Apply histogram equalization to improve contrast
    gray_image = cv2.equalizeHist(gray_image)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    # Adjusted face detection parameters for better detection
    faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))

    if len(faces) != 1:
        return {'success': False, 'message': 'Please ensure exactly one face is visible'}, 400

    (x, y, w, h) = faces[0]
    face_roi = gray_image[y:y+h, x:x+w]

    try:
        user = User.query.get(session['user_id'])
        if user.face_encoding is None:
            return {'success': False, 'message': 'Please register your face first'}
    
        # Resize face ROI to match training size
        face_roi_resized = cv2.resize(face_roi, (100, 100))
        
        recognizer = LBPHFaceRecognizer_create()
        recognizer.read('trained_faces.yml')
        label, confidence = recognizer.predict(face_roi_resized)
        predicted_user = None
        
        # Higher confidence threshold means more lenient matching
        if confidence <= confidence_threshold:
            predicted_user = User.query.get(label)
            
        if predicted_user and predicted_user.id == user.id:
            attendance = Attendance(user_id=user.id, method='face')
            db.session.add(attendance)
            db.session.commit()
            return {'success': True, 'message': 'Attendance marked successfully'}
        else:
            # More detailed feedback about the recognition attempt
            if confidence > confidence_threshold:
                return {'success': False, 'message': f'Face not recognized clearly enough (confidence: {confidence:.2f}). Please try again with better lighting and face position.'}
            else:
                return {'success': False, 'message': 'Face did not match registered face. Please try again.'}
    
    except Exception as e:
        app.logger.error(f'Face verification error: {str(e)}')
        return {'success': False, 'message': 'An unexpected error occurred. Please try again later.'}, 500

# Remove manual attendance route and related logic
@login_required
def manual_attendance():
    if request.method == 'POST':
        register_number = request.form.get('register_number')
        user = User.query.filter_by(register_number=register_number).first()
        
        if user:
            attendance = Attendance(user_id=user.id, method='manual')
            db.session.add(attendance)
            db.session.commit()
            flash('Attendance marked successfully')
            return redirect(url_for('dashboard'))
        
        flash('Invalid register number')
    return render_template('manual_attendance.html')

@app.route('/view-data')
@login_required
def view_data():
    users = User.query.all()
    attendance_records = Attendance.query.all()
    return render_template('view_data.html', users=users, attendance_records=attendance_records)

if __name__ == '__main__':
    # Run without SSL in development mode
    app.run(host='0.0.0.0', port=5000, debug=True)
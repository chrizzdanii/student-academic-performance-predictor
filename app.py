
from types import SimpleNamespace
import os
import re
from urllib.parse import quote_plus, urlparse, urlunparse
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from functools import wraps
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session, send_file
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import io
import json

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dominion-university-ml-project-2025-secure-key')


def sanitize_db_url(url):
    """Fix DATABASE_URL if the password contains unescaped special characters like @ or ]"""
    if not url or '://' not in url:
        return url

    scheme, rest = url.split('://', 1)

    if '@' not in rest:
        return url  # no credentials present, nothing to fix

    creds, host_part = rest.rsplit('@', 1)  # split on the LAST @ (real boundary)

    if ':' not in creds:
        return url  # no password to encode

    user, pwd = creds.split(':', 1)
    return f"{scheme}://{user}:{quote_plus(pwd)}@{host_part}"


app.config['SQLALCHEMY_DATABASE_URI'] = sanitize_db_url(os.environ.get('DATABASE_URL'))
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = '/tmp/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

db = SQLAlchemy(app)

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# ============================================================================
# DATABASE MODELS
# ============================================================================

class Student(db.Model):
    __tablename__ = 'students'
    
    id = db.Column(db.Integer, primary_key=True)
    matric_no = db.Column(db.String(20), unique=True, nullable=False, index=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(20), default='student')

    department = db.Column(db.String(100))
    
    # NEW: lecturer who created/owns this student
    created_by_lecturer_id = db.Column(db.Integer, db.ForeignKey('students.id'))
    
    # NEW: lecturer responsible for student (for predictions display)
    assigned_lecturer_id = db.Column(db.Integer, db.ForeignKey('students.id'))

    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    predictions = db.relationship(
    'Prediction',
    foreign_keys='Prediction.student_id',
    backref='student_ref',
    lazy=True,
    cascade='all, delete-orphan'
)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Prediction(db.Model):
    __tablename__ = 'predictions'
    
    id = db.Column(db.Integer, primary_key=True)
    
    student_id = db.Column(db.Integer, db.ForeignKey('students.id'), nullable=True)
    matric_no = db.Column(db.String(20), nullable=False, index=True)

    # NEW: lecturer who created this prediction
    lecturer_id = db.Column(db.Integer, db.ForeignKey('students.id'), nullable=False, index=True)
    
    # Input features (exactly 7 for the model)
    study_hours = db.Column(db.Float, nullable=False)
    attendance = db.Column(db.Float, nullable=False)
    sleep_hours = db.Column(db.Float, nullable=False)
    past_grade = db.Column(db.Float, nullable=False)
    assignments_avg = db.Column(db.Float, nullable=False)
    participation = db.Column(db.Float, nullable=False)
    internet_access = db.Column(db.Integer, nullable=False)  # 0 or 1
    
    # Additional data (not sent to model)
    hostel_resident = db.Column(db.Integer, nullable=True)
    
    # Prediction results
    predicted_label = db.Column(db.String(20), nullable=False)
    prob_fail = db.Column(db.Float)
    prob_pass = db.Column(db.Float)
    prob_distinction = db.Column(db.Float)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)


# ============================================================================
# MODEL LOADING
# ============================================================================

MODEL_PATH = 'models/model.joblib'
ENCODER_PATH = 'models/encoder.joblib'

ml_model = None
label_encoder = None
feature_names = ['study_hours', 'attendance', 'sleep_hours', 'past_grade', 
                 'assignments_avg', 'participation', 'internet_access']

def load_model():
    """Load the trained model and encoder"""
    global ml_model, label_encoder
    
    try:
        if os.path.exists(MODEL_PATH):
            ml_model = joblib.load(MODEL_PATH)
            app.logger.info(f"✓ Model loaded successfully. Expected features: {ml_model.n_features_in_}")
        else:
            app.logger.warning(f"⚠ Model file not found at {MODEL_PATH}")
            
        if os.path.exists(ENCODER_PATH):
            label_encoder = joblib.load(ENCODER_PATH)
            app.logger.info("✓ Encoder loaded successfully")
        else:
            app.logger.warning(f"⚠ Encoder file not found at {ENCODER_PATH}")
            
    except Exception as e:
        app.logger.error(f"✗ Error loading model/encoder: {str(e)}")


def get_model_info():
    """Get model information for display"""
    if ml_model is None:
        return None
    
    try:
        info = {
            'n_features': ml_model.n_features_in_,
            'n_classes': len(ml_model.classes_),
            'classes': ml_model.classes_.tolist(),
            'feature_names': feature_names,
        }
        
        if hasattr(ml_model, 'feature_importances_'):
            importances = ml_model.feature_importances_
            info['feature_importances'] = [
                {'feature': name, 'importance': float(imp)}
                for name, imp in zip(feature_names, importances)
            ]
            info['feature_importances'].sort(key=lambda x: x['importance'], reverse=True)
        
        return info
    except Exception as e:
        app.logger.error(f"Error getting model info: {str(e)}")
        return None


def make_prediction(features_dict):
    """Make prediction using the loaded model"""
    if ml_model is None:
        return {'error': 'Model not loaded. Please ensure model.joblib is in the models/ folder.'}

    try:
        feature_values = []
        for feature in feature_names:
            if feature not in features_dict:
                return {'error': f'Missing required feature: {feature}'}
            feature_values.append(float(features_dict[feature]))

        if len(feature_values) != 7:
            return {'error': f'Model expects exactly 7 features, got {len(feature_values)}'}

        X = np.array([feature_values])

        if X.shape[1] != ml_model.n_features_in_:
            return {
                'error': f'Feature shape mismatch. Model expects {ml_model.n_features_in_} features, got {X.shape[1]}'
            }

        pred_encoded = ml_model.predict(X)[0]

        # FIXED: proper if/else indentation
        if label_encoder is not None:
            prediction = label_encoder.inverse_transform([pred_encoded])[0]
            class_names = label_encoder.classes_
        else:
            mapping = {0: "Fail", 1: "Pass", 2: "Distinction"}
            prediction = mapping.get(pred_encoded, str(pred_encoded))
            class_names = ml_model.classes_

        probabilities = ml_model.predict_proba(X)[0]

        prob_dict = {str(cls): float(prob) for cls, prob in zip(class_names, probabilities)}

        result = {
            'prediction': str(prediction),
            'probabilities': prob_dict,
            'prob_fail': prob_dict.get('Fail', 0.0),
            'prob_pass': prob_dict.get('Pass', 0.0),
            'prob_distinction': prob_dict.get('Distinction', 0.0),
        }

        return result

    except Exception as e:
        app.logger.error(f"Prediction error: {str(e)}")
        return {'error': f'Prediction failed: {str(e)}'}


# ============================================================================
# AUTHENTICATION DECORATORS
# ============================================================================

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def lecturer_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        
        user = Student.query.get(session['user_id'])
        if not user or user.role != 'lecturer':
            flash('Access denied. Lecturer privileges required.', 'danger')
            return redirect(url_for('student_dashboard'))
        
        return f(*args, **kwargs)
    return decorated_function


# ============================================================================
# ROUTES - AUTHENTICATION
# ============================================================================

@app.route('/')
def index():
    """Landing page"""
    if 'user_id' in session:
        user = Student.query.get(session['user_id'])
        if user and user.role == 'lecturer':
            return redirect(url_for('lecturer_dashboard'))
        return redirect(url_for('student_dashboard'))
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Student registration"""
    if request.method == 'POST':
        matric_no = request.form.get('matric_no', '').strip()
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if not all([matric_no, name, email, password, confirm_password]):
            flash('All fields are required.', 'danger')
            return render_template('register.html')
        
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html')
        
        if len(password) < 6:
            flash('Password must be at least 6 characters long.', 'danger')
            return render_template('register.html')
        
        # Check if matric number already exists
        existing_student = Student.query.filter_by(matric_no=matric_no).first()
        if existing_student:
            flash('Matric number already registered.', 'danger')
            return render_template('register.html')
        
        # Check if email already exists
        existing_email = Student.query.filter_by(email=email).first()
        if existing_email:
            flash('Email already registered.', 'danger')
            return render_template('register.html')
        
        # Create new student
        new_student = Student(
            matric_no=matric_no,
            name=name,
            email=email,
            role='student'
        )
        new_student.set_password(password)
        
        try:
            db.session.add(new_student)
            db.session.commit()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            app.logger.error(f"Registration error: {str(e)}")
            flash('Registration failed. Please try again.', 'danger')
    
    return render_template('register.html')


@app.route('/register-lecturer', methods=['GET', 'POST'])
def register_lecturer():
    """Lecturer registration"""
    if request.method == 'POST':
        staff_id = request.form.get('staff_id', '').strip()
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        department = request.form.get('department', '').strip()
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        registration_code = request.form.get('registration_code', '').strip()
        
        # Validation
        if not all([staff_id, name, email, department, password, confirm_password, registration_code]):
            flash('All fields are required.', 'danger')
            return render_template('register_lecturer.html')
        
       
        LECTURER_REGISTRATION_CODE = "DOMINION2025"  
        if registration_code != LECTURER_REGISTRATION_CODE:
            flash('Invalid registration code. Please contact the administrator.', 'danger')
            return render_template('register_lecturer.html')
        
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register_lecturer.html')
        
        if len(password) < 8:
            flash('Password must be at least 8 characters long.', 'danger')
            return render_template('register_lecturer.html')
        
        # Check if staff ID already exists
        existing_lecturer = Student.query.filter_by(matric_no=staff_id).first()
        if existing_lecturer:
            flash('Staff ID already registered.', 'danger')
            return render_template('register_lecturer.html')
        
        # Check if email already exists
        existing_email = Student.query.filter_by(email=email).first()
        if existing_email:
            flash('Email already registered.', 'danger')
            return render_template('register_lecturer.html')
        
        # Create new lecturer
        new_lecturer = Student(
            matric_no=staff_id,
            name=name,
            email=email,
            department=department,
            role='lecturer'
        )
        new_lecturer.set_password(password)
        
        try:
            db.session.add(new_lecturer)
            db.session.commit()
            flash('Lecturer account created successfully! Please log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            app.logger.error(f"Lecturer registration error: {str(e)}")
            flash('Registration failed. Please try again.', 'danger')
    
    return render_template('register_lecturer.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if request.method == 'POST':
        identifier = request.form.get('matric_no', '').strip()
        password = request.form.get('password')
        
        if not identifier or not password:
            flash('Please provide both ID/matric number and password.', 'danger')
            return render_template('login.html')
        
        user = Student.query.filter_by(matric_no=identifier).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['matric_no'] = user.matric_no
            session['role'] = user.role
            session['name'] = user.name
            session['email'] = user.email
            
            flash(f'Welcome back, {user.name}!', 'success')
            
            if user.role == 'lecturer':
                return redirect(url_for('lecturer_dashboard'))
            return redirect(url_for('student_dashboard'))
        else:
            flash('Invalid ID/matric number or password.', 'danger')
    
    return render_template('login.html')


@app.route('/logout')
def logout():
    """User logout"""
    session.clear()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('index'))


# ============================================================================
# ROUTES - STUDENT DASHBOARD
# ============================================================================

@app.route('/student/dashboard')
@login_required
def student_dashboard():
    user = Student.query.get(session.get('user_id'))
    if not user:
        session.clear()
        flash("Session expired. Please log in again.", "warning")
        return redirect(url_for("login"))

    if user.role == 'lecturer':
        return redirect(url_for('lecturer_dashboard'))

    predictions = Prediction.query.filter_by(matric_no=user.matric_no).order_by(Prediction.created_at.desc()).all()

    predictions_data = []
    for p in predictions:
        lecturer = Student.query.get(p.lecturer_id) if p.lecturer_id else None

        predictions_data.append({
            "id": p.id,
            "matric_no": p.matric_no,
            "study_hours": p.study_hours,
            "attendance": p.attendance,
            "sleep_hours": p.sleep_hours,
            "past_grade": p.past_grade,
            "assignments_avg": p.assignments_avg,
            "participation": p.participation,
            "internet_access": p.internet_access,
            "predicted_label": p.predicted_label,
            "prob_fail": p.prob_fail,
            "prob_pass": p.prob_pass,
            "prob_distinction": p.prob_distinction,
            "created_at": p.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            
            # ✅ NEW FIELD
            "lecturer_name": lecturer.name if lecturer else "System / Self Prediction"
        })

    

    total_predictions = len(predictions)
    fail_count = sum(1 for p in predictions if p.predicted_label == 'Fail')
    pass_count = sum(1 for p in predictions if p.predicted_label == 'Pass')
    distinction_count = sum(1 for p in predictions if p.predicted_label == 'Distinction')

    latest = None
    if predictions:
        p = predictions[0]
        lecturer = Student.query.get(p.lecturer_id) if p.lecturer_id else None

        latest = SimpleNamespace(
            id=p.id,
            predicted_label=p.predicted_label,
            prob_fail=p.prob_fail,
            prob_pass=p.prob_pass,
            prob_distinction=p.prob_distinction,
            study_hours=p.study_hours,
            attendance=p.attendance,
            sleep_hours=p.sleep_hours,
            past_grade=p.past_grade,
            assignments_avg=p.assignments_avg,
            participation=p.participation,
            internet_access=p.internet_access,
            created_at=p.created_at,
            lecturer_name=lecturer.name if lecturer else "System / Self Prediction"
        )

    stats = {
        'total': total_predictions,
        'fail': fail_count,
        'pass': pass_count,
        'distinction': distinction_count
    }

    return render_template(
        'student_dashboard.html',
        user=user,
        predictions=predictions_data,   # ✅ FIX HERE
        stats=stats,
        latest=latest
    )
@app.route('/student/predict', methods=['GET', 'POST'])
@login_required
def student_predict():
    """Single prediction for student"""
    user = Student.query.get(session.get('user_id'))
    if not user:
        session.clear()
        flash("Session expired. Please log in again.", "warning")
        return redirect(url_for("login"))
    
    if user.role == 'lecturer':
        flash('Lecturers cannot make personal predictions.', 'warning')
        return redirect(url_for('lecturer_dashboard'))
    
    if request.method == 'POST':
        try:
            features = {
                'study_hours': float(request.form.get('study_hours', 0)),
                'attendance': float(request.form.get('attendance', 0)),
                'sleep_hours': float(request.form.get('sleep_hours', 0)),
                'past_grade': float(request.form.get('past_grade', 0)),
                'assignments_avg': float(request.form.get('assignments_avg', 0)),
                'participation': float(request.form.get('participation', 0)),
                'internet_access': int(request.form.get('internet_access', 0))
            }
            
            # Validate ranges
            if not (0 <= features['attendance'] <= 100):
                flash('Attendance must be between 0 and 100.', 'danger')
                return render_template(
    'student_predict.html',
    user=user,
    prediction_result=None,
    features={}
)
            
            if not (0 <= features['participation'] <= 10):
                flash('Participation must be between 0 and 10.', 'danger')
                return render_template(
    'student_predict.html',
    user=user,
    prediction_result=None,
    features={}
)
            
            if features['study_hours'] < 0 or features['sleep_hours'] < 0:
                flash('Hours cannot be negative.', 'danger')
                return render_template(
    'student_predict.html',
    user=user,
    prediction_result=None,
    features={}
)
            
            if not (0 <= features['past_grade'] <= 100):
                flash('Past grade must be between 0 and 100.', 'danger')
                return render_template(
    'student_predict.html',
    user=user,
    prediction_result=None,
    features={}
)
            
            if not (0 <= features['assignments_avg'] <= 100):
                flash('Assignment average must be between 0 and 100.', 'danger')
                return render_template(
    'student_predict.html',
    user=user,
    prediction_result=None,
    features={}
)
            
            result = make_prediction(features)
            
            if 'error' in result:
                flash(result['error'], 'danger')
                return render_template(
    'student_predict.html',
    user=user,
    prediction_result=None,
    features=features
)
            
            new_prediction = Prediction(
                student_id=user.id,
                matric_no=user.matric_no,
                lecturer_id=user.assigned_lecturer_id,
                study_hours=features['study_hours'],
                attendance=features['attendance'],
                sleep_hours=features['sleep_hours'],
                past_grade=features['past_grade'],
                assignments_avg=features['assignments_avg'],
                participation=features['participation'],
                internet_access=features['internet_access'],
                predicted_label=result['prediction'],
                prob_fail=result['prob_fail'],
                prob_pass=result['prob_pass'],
                prob_distinction=result['prob_distinction']
            )
            
            db.session.add(new_prediction)
            db.session.commit()
            
            flash('Prediction generated successfully!', 'success')
            prediction_result = SimpleNamespace(**result)
            
            return render_template(
                'student_predict.html',
                user=user,
                prediction_result=prediction_result,
                features=features
)
            
        except ValueError as e:
            flash('Invalid input values. Please check your entries.', 'danger')
            return render_template(
                'student_predict.html',
                user=user,
                prediction_result=None,
                features=features
            )

        except Exception as e:
            app.logger.error(f"Prediction error: {str(e)}")
            flash('An error occurred during prediction.', 'danger')
            return render_template(
                'student_predict.html',
                user=user,
                prediction_result=None,
                features=features
            )
        
    
    return render_template(
    'student_predict.html',
    user=user,
    prediction_result=None,
    features={}
)


@app.route('/student/history')
@login_required
def student_history():
    """View prediction history"""
    user = Student.query.get(session.get('user_id'))

    if not user:
        session.clear()
        flash("Session expired. Please log in again.", "warning")
        return redirect(url_for("login"))
    
    if user.role == 'lecturer':
        return redirect(url_for('lecturer_dashboard'))
    
    predictions = Prediction.query.filter_by(
        matric_no=user.matric_no
    ).order_by(Prediction.created_at.desc()).all()
    
    return render_template('student_history.html', 
                         user=user, 
                         predictions=predictions)


# ============================================================================
# ROUTES - LECTURER DASHBOARD
# ============================================================================

@app.route('/lecturer/dashboard')
@lecturer_required
def lecturer_dashboard():
    """Lecturer dashboard with analytics"""
    user = Student.query.get(session.get('user_id'))

    if not user:
        session.clear()
        flash("Session expired. Please log in again.", "warning")
        return redirect(url_for("login"))
    
    all_predictions = Prediction.query.filter_by(
    lecturer_id=session['user_id']
).order_by(Prediction.created_at.desc()).all()
    
    total_students = db.session.query(Prediction.matric_no).filter_by(
    lecturer_id=session['user_id']
).distinct().count()
    total_predictions = len(all_predictions)
    fail_count = sum(1 for p in all_predictions if p.predicted_label == 'Fail')
    pass_count = sum(1 for p in all_predictions if p.predicted_label == 'Pass')
    distinction_count = sum(1 for p in all_predictions if p.predicted_label == 'Distinction')
    
    stats = {
        'total_students': total_students,
        'total_predictions': total_predictions,
        'fail': fail_count,
        'pass': pass_count,
        'distinction': distinction_count
    }
    
    model_info = get_model_info()
    recent_predictions = all_predictions[:10]
    
    return render_template('lecturer_dashboard.html', 
                         user=user,
                         stats=stats,
                         model_info=model_info,
                         recent_predictions=recent_predictions)


@app.route('/lecturer/students')
@lecturer_required
def lecturer_students():
    """View all student predictions with filtering"""
    user = Student.query.get(session.get('user_id'))

    if not user:
        session.clear()
        flash("Session expired. Please log in again.", "warning")
        return redirect(url_for("login"))
    
    search = request.args.get('search', '').strip()
    label_filter = request.args.get('label', '')
    sort_by = request.args.get('sort', 'created_at')
    order = request.args.get('order', 'desc')
    
    query = Prediction.query.filter_by(
    lecturer_id=session['user_id']
)
    
    if search:
        query = query.filter(Prediction.matric_no.contains(search))
    
    if label_filter:
        query = query.filter(Prediction.predicted_label == label_filter)
    
    if sort_by == 'matric_no':
        col = Prediction.matric_no
    elif sort_by == 'predicted_label':
        col = Prediction.predicted_label
    elif sort_by == 'attendance':
        col = Prediction.attendance
    else:
        col = Prediction.created_at
    
    if order == 'asc':
        query = query.order_by(col.asc())
    else:
        query = query.order_by(col.desc())
    
    predictions = query.all()
    
    return render_template('lecturer_students.html',
                         user=user,
                         predictions=predictions,
                         search=search,
                         label_filter=label_filter,
                         sort_by=sort_by,
                         order=order)


@app.route('/lecturer/import', methods=['GET', 'POST'])
@lecturer_required
def lecturer_import():
    """Bulk import students from Excel/CSV"""
    user = Student.query.get(session.get('user_id'))

    if not user:
        session.clear()
        flash("Session expired. Please log in again.", "warning")
        return redirect(url_for("login"))
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded.', 'danger')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected.', 'danger')
            return redirect(request.url)
        
        if not (file.filename.endswith('.xlsx') or file.filename.endswith('.csv')):
            flash('Please upload a .xlsx or .csv file.', 'danger')
            return redirect(request.url)
        
        try:
            if file.filename.endswith('.xlsx'):
                df = pd.read_excel(file)
            else:
                df = pd.read_csv(file)
            
            required_cols = ['Matric_No', 'study_hours', 'attendance', 'sleep_hours',
                           'past_grade', 'assignments_avg', 'participation', 'internet_access']
            
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                flash(f'Missing required columns: {", ".join(missing_cols)}', 'danger')
                return redirect(request.url)
            
            processed = 0
            skipped = 0
            skipped_reasons = []
            
            for idx, row in df.iterrows():
                try:
                    matric_no = str(row['Matric_No']).strip()
                    
                    features = {
                        'study_hours': float(row['study_hours']),
                        'attendance': float(row['attendance']),
                        'sleep_hours': float(row['sleep_hours']),
                        'past_grade': float(row['past_grade']),
                        'assignments_avg': float(row['assignments_avg']),
                        'participation': float(row['participation']),
                        'internet_access': int(row['internet_access'])
                    }
                    
                    if not (0 <= features['attendance'] <= 100):
                        skipped += 1
                        skipped_reasons.append(f"Row {idx+2}: Attendance out of range (0-100)")
                        continue
                    
                    if not (0 <= features['participation'] <= 10):
                        skipped += 1
                        skipped_reasons.append(f"Row {idx+2}: Participation out of range (0-10)")
                        continue
                    
                    if features['study_hours'] < 0 or features['sleep_hours'] < 0:
                        skipped += 1
                        skipped_reasons.append(f"Row {idx+2}: Negative hours not allowed")
                        continue
                    
                    result = make_prediction(features)
                    
                    if 'error' in result:
                        skipped += 1
                        skipped_reasons.append(f"Row {idx+2}: {result['error']}")
                        continue
                    
                    hostel_resident = None
                    if 'hostel_resident' in df.columns:
                        try:
                            hostel_resident = int(row['hostel_resident'])
                        except:
                            pass
                    
                    prediction = Prediction(
                        matric_no=matric_no,
                        lecturer_id=session['user_id'],
                        study_hours=features['study_hours'],
                        attendance=features['attendance'],
                        sleep_hours=features['sleep_hours'],
                        past_grade=features['past_grade'],
                        assignments_avg=features['assignments_avg'],
                        participation=features['participation'],
                        internet_access=features['internet_access'],
                        hostel_resident=hostel_resident,
                        predicted_label=result['prediction'],
                        prob_fail=result['prob_fail'],
                        prob_pass=result['prob_pass'],
                        prob_distinction=result['prob_distinction']
                    )
                    
                    db.session.add(prediction)
                    processed += 1
                    
                except Exception as e:
                    skipped += 1
                    skipped_reasons.append(f"Row {idx+2}: {str(e)}")
            
            db.session.commit()
            
            flash(f'Import complete! Processed: {processed}, Skipped: {skipped}', 'success')
            
            if skipped_reasons:
                for reason in skipped_reasons[:10]:
                    flash(reason, 'warning')
            
            return redirect(url_for('lecturer_students'))
            
        except Exception as e:
            db.session.rollback()
            app.logger.error(f"Import error: {str(e)}")
            flash(f'Import failed: {str(e)}', 'danger')
    
    return render_template('lecturer_import.html', user=user)


@app.route('/lecturer/export')
@lecturer_required
def lecturer_export():
    """Export predictions to Excel"""
    try:
        predictions = Prediction.query.filter_by(
    lecturer_id=session['user_id']
).order_by(Prediction.created_at.desc()).all()
        
        data = []
        for p in predictions:
            data.append({
                'Matric_No': p.matric_no,
                'Study_Hours': p.study_hours,
                'Attendance': p.attendance,
                'Sleep_Hours': p.sleep_hours,
                'Past_Grade': p.past_grade,
                'Assignments_Avg': p.assignments_avg,
                'Participation': p.participation,
                'Internet_Access': p.internet_access,
                'Predicted_Label': p.predicted_label,
                'Prob_Fail': round(p.prob_fail, 4),
                'Prob_Pass': round(p.prob_pass, 4),
                'Prob_Distinction': round(p.prob_distinction, 4),
                'Created_At': p.created_at.strftime('%Y-%m-%d %H:%M:%S')
            })
        
        df = pd.DataFrame(data)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Predictions')
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
        )
        
    except Exception as e:
        app.logger.error(f"Export error: {str(e)}")
        flash('Export failed. Please try again.', 'danger')
        return redirect(url_for('lecturer_dashboard'))


@app.route('/lecturer/delete/<int:prediction_id>', methods=['POST'])
@lecturer_required
def delete_prediction(prediction_id):
    """Delete a single prediction"""
    try:
        prediction = Prediction.query.get_or_404(prediction_id)
        db.session.delete(prediction)
        db.session.commit()
        flash('Prediction deleted successfully.', 'success')
    except Exception as e:
        db.session.rollback()
        app.logger.error(f"Delete error: {str(e)}")
        flash('Delete failed.', 'danger')
    
    return redirect(url_for('lecturer_students'))


@app.route('/lecturer/bulk-delete', methods=['POST'])
@lecturer_required
def bulk_delete():
    """Bulk delete predictions"""
    try:
        prediction_ids = request.form.getlist('prediction_ids[]')
        
        if not prediction_ids:
            flash('No predictions selected.', 'warning')
            return redirect(url_for('lecturer_students'))
        
        count = Prediction.query.filter(Prediction.id.in_(prediction_ids)).delete(synchronize_session=False)
        db.session.commit()
        
        flash(f'{count} prediction(s) deleted successfully.', 'success')
        
    except Exception as e:
        db.session.rollback()
        app.logger.error(f"Bulk delete error: {str(e)}")
        flash('Bulk delete failed.', 'danger')
    
    return redirect(url_for('lecturer_students'))


@app.route('/lecturer/create-student', methods=['GET', 'POST'])
@lecturer_required
def lecturer_create_student():
    """Create a new student account"""
    user = Student.query.get(session['user_id'])
    
    if request.method == 'POST':
        matric_no = request.form.get('matric_no', '').strip()
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', 'student123')
        
        if not matric_no or not name or not email:
            flash('Matric number, name, and email are required.', 'danger')
            return render_template('create_student.html', user=user)
        
        existing = Student.query.filter_by(matric_no=matric_no).first()
        if existing:
            flash('Matric number already exists.', 'danger')
            return render_template('create_student.html', user=user)
        
        existing_email = Student.query.filter_by(email=email).first()
        if existing_email:
            flash('Email already exists.', 'danger')
            return render_template('create_student.html', user=user)
        
        new_student = Student(
            matric_no=matric_no,
            name=name,
            email=email,
            role='student'
        )
        new_student.set_password(password)
        
        try:
            db.session.add(new_student)
            db.session.commit()
            flash(f'Student account created for {name}. Password: {password}', 'success')
            return redirect(url_for('lecturer_dashboard'))
        except Exception as e:
            db.session.rollback()
            app.logger.error(f"Create student error: {str(e)}")
            flash('Failed to create student account.', 'danger')
    
    return render_template('create_student.html', user=user)


@app.route('/lecturer/analytics')
@lecturer_required
def lecturer_analytics():
    """Advanced analytics page"""
    user = Student.query.get(session.get('user_id'))

    if not user:
        session.clear()
        flash("Session expired. Please log in again.", "warning")
        return redirect(url_for("login"))
    
    all_predictions = Prediction.query.filter_by(
    lecturer_id=session['user_id']
).all()
    
    stats = {
        'total': len(all_predictions),
        'fail': sum(1 for p in all_predictions if p.predicted_label == 'Fail'),
        'pass': sum(1 for p in all_predictions if p.predicted_label == 'Pass'),
        'distinction': sum(1 for p in all_predictions if p.predicted_label == 'Distinction')
    }
    
    metrics_by_class = {}
    for label in ['Fail', 'Pass', 'Distinction']:
        preds = [p for p in all_predictions if p.predicted_label == label]
        if preds:
            metrics_by_class[label] = {
                'avg_attendance': sum(p.attendance for p in preds) / len(preds),
                'avg_study_hours': sum(p.study_hours for p in preds) / len(preds),
                'avg_participation': sum(p.participation for p in preds) / len(preds),
                'count': len(preds)
            }
    
    model_info = get_model_info()
    
    return render_template('lecturer_analytics.html',
                         user=user,
                         stats=stats,
                         metrics_by_class=metrics_by_class,
                         model_info=model_info)


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        features = {
            'study_hours': float(data.get('study_hours', 0)),
            'attendance': float(data.get('attendance', 0)),
            'sleep_hours': float(data.get('sleep_hours', 0)),
            'past_grade': float(data.get('past_grade', 0)),
            'assignments_avg': float(data.get('assignments_avg', 0)),
            'participation': float(data.get('participation', 0)),
            'internet_access': int(data.get('internet_access', 0))
        }
        
        result = make_prediction(features)
        
        if 'error' in result:
            return jsonify({'success': False, 'error': result['error']}), 400
        
        return jsonify({'success': True, 'result': result})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/download-template')
def download_template():
    """Download Excel template for bulk import"""
    try:
        template_data = {
            'Matric_No': ['STU001', 'STU002', 'STU003'],
            'study_hours': [5.0, 3.0, 7.0],
            'attendance': [85.0, 70.0, 95.0],
            'sleep_hours': [7.0, 6.0, 8.0],
            'past_grade': [65.0, 55.0, 80.0],
            'assignments_avg': [70.0, 60.0, 85.0],
            'participation': [7, 5, 9],
            'internet_access': [1, 0, 1],
            'hostel_resident': [1, 0, 1]
        }
        
        df = pd.DataFrame(template_data)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Template')
        output.seek(0)
        
        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name='template_students.xlsx'
        )
    except Exception as e:
        app.logger.error(f"Template download error: {str(e)}")
        flash('Failed to generate template.', 'danger')
        return redirect(url_for('index'))


@app.route('/download-model')
@lecturer_required
def download_model():
    """Download the trained model file"""
    try:
        if os.path.exists(MODEL_PATH):
            return send_file(
                MODEL_PATH,
                as_attachment=True,
                download_name='model.joblib'
            )
        else:
            flash('Model file not found.', 'danger')
            return redirect(url_for('lecturer_dashboard'))
    except Exception as e:
        flash(f'Error downloading model: {str(e)}', 'danger')
        return redirect(url_for('lecturer_dashboard'))


@app.route('/download-encoder')
@lecturer_required
def download_encoder():
    """Download the encoder file"""
    try:
        if os.path.exists(ENCODER_PATH):
            return send_file(
                ENCODER_PATH,
                as_attachment=True,
                download_name='encoder.joblib'
            )
        else:
            flash('Encoder file not found.', 'danger')
            return redirect(url_for('lecturer_dashboard'))
    except Exception as e:
        flash(f'Error downloading encoder: {str(e)}', 'danger')
        return redirect(url_for('lecturer_dashboard'))

@app.route('/debug-db-user')
def debug_db_user():
    url = app.config.get('SQLALCHEMY_DATABASE_URI', '')
    if '@' in url and '://' in url:
        scheme, rest = url.split('://', 1)
        creds, host = rest.rsplit('@', 1)
        user = creds.split(':', 1)[0]
        return f"user={user}, host={host}"
    return "no url configured"

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404


@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500


# ============================================================================
# INITIALIZATION
# ============================================================================

def init_db():
    """Initialize database"""
    with app.app_context():
        db.create_all()
        print("✓ Database tables created")


# ============================================================================
# MAIN
# ============================================================================

try:
    with app.app_context():
        db.create_all()
    app.logger.info("Database tables checked/created successfully.")
except Exception as e:
    app.logger.error(f"Database init failed: {e}")

try:
    load_model()
    app.logger.info("Model load attempted.")
except Exception as e:
    app.logger.error(f"Model load failed: {e}")

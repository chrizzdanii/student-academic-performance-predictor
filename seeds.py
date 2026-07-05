"""
Database Seeding Script
Creates initial lecturer and sample student accounts
"""
import sys
from app import app, db, Student, Prediction
from datetime import datetime, timedelta
import random

def seed_database():
    """Seed the database with initial data"""
    with app.app_context():
        # Drop all tables and recreate
        print("Creating database tables...")
        db.create_all()
        
        # Check if lecturer already exists
        existing_lecturer = Student.query.filter_by(matric_no='LEC001').first()
        if existing_lecturer:
            print("⚠ Lecturer account already exists. Skipping seed.")
            return
        
        # Create Lecturer account
        print("Creating lecturer account...")
        lecturer = Student(
            matric_no='LEC001',
            name='Dr. Johnson Adeyemi',
            email='lecturer@dominion.edu',
            role='lecturer'
        )
        lecturer.set_password('LecturerPass123')
        db.session.add(lecturer)
        
        # Create sample students
        print("Creating sample student accounts...")
        sample_students = [
            {'matric_no': 'DU/CSC/20/001', 'name': 'Chioma Okoro', 'email': 'chioma.okoro@student.dominion.edu'},
            {'matric_no': 'DU/CSC/20/002', 'name': 'Ibrahim Mohammed', 'email': 'ibrahim.mohammed@student.dominion.edu'},
            {'matric_no': 'DU/CSC/20/003', 'name': 'Blessing Eze', 'email': 'blessing.eze@student.dominion.edu'},
            {'matric_no': 'DU/CSC/20/004', 'name': 'Oluwaseun Adeleke', 'email': 'oluwaseun.adeleke@student.dominion.edu'},
            {'matric_no': 'DU/CSC/20/005', 'name': 'Fatima Bello', 'email': 'fatima.bello@student.dominion.edu'},
        ]
        
        for student_data in sample_students:
            student = Student(
                matric_no=student_data['matric_no'],
                name=student_data['name'],
                email=student_data['email'],
                role='student'
            )
            student.set_password('student123')  # Default password
            db.session.add(student)
        
        # Create sample prediction data
        print("Creating sample prediction records...")
        sample_predictions = [
            {
                'matric_no': 'DU/CSC/20/001',
                'study_hours': 6.5,
                'attendance': 90.0,
                'sleep_hours': 7.5,
                'past_grade': 75.0,
                'assignments_avg': 82.0,
                'participation': 8,
                'internet_access': 1,
                'predicted_label': 'Distinction',
                'prob_fail': 0.05,
                'prob_pass': 0.25,
                'prob_distinction': 0.70
            },
            {
                'matric_no': 'DU/CSC/20/002',
                'study_hours': 4.0,
                'attendance': 75.0,
                'sleep_hours': 6.0,
                'past_grade': 62.0,
                'assignments_avg': 68.0,
                'participation': 6,
                'internet_access': 1,
                'predicted_label': 'Pass',
                'prob_fail': 0.15,
                'prob_pass': 0.70,
                'prob_distinction': 0.15
            },
            {
                'matric_no': 'DU/CSC/20/003',
                'study_hours': 2.5,
                'attendance': 55.0,
                'sleep_hours': 5.0,
                'past_grade': 45.0,
                'assignments_avg': 50.0,
                'participation': 3,
                'internet_access': 0,
                'predicted_label': 'Fail',
                'prob_fail': 0.75,
                'prob_pass': 0.20,
                'prob_distinction': 0.05
            },
            {
                'matric_no': 'DU/CSC/20/004',
                'study_hours': 7.0,
                'attendance': 95.0,
                'sleep_hours': 8.0,
                'past_grade': 85.0,
                'assignments_avg': 88.0,
                'participation': 9,
                'internet_access': 1,
                'predicted_label': 'Distinction',
                'prob_fail': 0.02,
                'prob_pass': 0.18,
                'prob_distinction': 0.80
            },
            {
                'matric_no': 'DU/CSC/20/005',
                'study_hours': 5.0,
                'attendance': 80.0,
                'sleep_hours': 7.0,
                'past_grade': 68.0,
                'assignments_avg': 72.0,
                'participation': 7,
                'internet_access': 1,
                'predicted_label': 'Pass',
                'prob_fail': 0.10,
                'prob_pass': 0.75,
                'prob_distinction': 0.15
            }
        ]
        
        for pred_data in sample_predictions:
            # Find the student
            student = Student.query.filter_by(matric_no=pred_data['matric_no']).first()
            
            prediction = Prediction(
                student_id=student.id if student else None,
                matric_no=pred_data['matric_no'],
                study_hours=pred_data['study_hours'],
                attendance=pred_data['attendance'],
                sleep_hours=pred_data['sleep_hours'],
                past_grade=pred_data['past_grade'],
                assignments_avg=pred_data['assignments_avg'],
                participation=pred_data['participation'],
                internet_access=pred_data['internet_access'],
                predicted_label=pred_data['predicted_label'],
                prob_fail=pred_data['prob_fail'],
                prob_pass=pred_data['prob_pass'],
                prob_distinction=pred_data['prob_distinction'],
                created_at=datetime.utcnow() - timedelta(days=random.randint(1, 30))
            )
            db.session.add(prediction)
        
        # Commit all changes
        db.session.commit()
        
        print("\n" + "="*60)
        print("✓ Database seeded successfully!")
        print("="*60)
        print("\nLECTURER ACCOUNT:")
        print("  Matric No: LEC001")
        print("  Password: LecturerPass123")
        print("  Email: lecturer@dominion.edu")
        print("\nSAMPLE STUDENT ACCOUNTS (Password: student123):")
        for student in sample_students:
            print(f"  - {student['matric_no']} ({student['name']})")
        print("\n" + "="*60)


if __name__ == '__main__':
    try:
        seed_database()
    except Exception as e:
        print(f"\n✗ Error seeding database: {str(e)}")
        sys.exit(1)
"""
Test suite for ML model and prediction functionality
"""
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import app, db, Student, Prediction, make_prediction, load_model
import numpy as np


@pytest.fixture
def client():
    """Create test client"""
    app.config['TESTING'] = True
    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///:memory:'
    
    with app.test_client() as client:
        with app.app_context():
            db.create_all()
            load_model()
            yield client
            db.session.remove()
            db.drop_all()


@pytest.fixture
def sample_features():
    """Sample feature dict for testing"""
    return {
        'study_hours': 5.0,
        'attendance': 85.0,
        'sleep_hours': 7.0,
        'past_grade': 70.0,
        'assignments_avg': 75.0,
        'participation': 7,
        'internet_access': 1
    }


def test_model_loading():
    """Test that model loads successfully"""
    with app.app_context():
        load_model()
        from app import ml_model, label_encoder
        
        assert ml_model is not None, "Model should be loaded"
        # Test model has expected features
        if ml_model is not None:
            assert ml_model.n_features_in_ == 7, "Model should expect 7 features"


def test_prediction_valid_input(sample_features):
    """Test prediction with valid input"""
    with app.app_context():
        load_model()
        result = make_prediction(sample_features)
        
        # Check result structure
        assert 'prediction' in result, "Result should contain prediction"
        assert 'probabilities' in result, "Result should contain probabilities"
        assert result['prediction'] in ['Fail', 'Pass', 'Distinction'], "Prediction should be valid class"
        
        # Check probabilities sum to 1
        prob_sum = result['prob_fail'] + result['prob_pass'] + result['prob_distinction']
        assert abs(prob_sum - 1.0) < 0.01, "Probabilities should sum to approximately 1"


def test_prediction_missing_feature():
    """Test prediction with missing feature"""
    with app.app_context():
        load_model()
        incomplete_features = {
            'study_hours': 5.0,
            'attendance': 85.0,
            # Missing other features
        }
        
        result = make_prediction(incomplete_features)
        assert 'error' in result, "Should return error for missing features"


def test_prediction_invalid_feature_count():
    """Test prediction with wrong number of features"""
    with app.app_context():
        load_model()
        wrong_features = {
            'study_hours': 5.0,
            'attendance': 85.0,
            'extra_feature': 10.0  # Wrong features
        }
        
        result = make_prediction(wrong_features)
        assert 'error' in result, "Should return error for wrong feature count"


def test_api_predict_endpoint(client, sample_features):
    """Test the API prediction endpoint"""
    # Create and login a test student
    with app.app_context():
        student = Student(
            matric_no='TEST001',
            name='Test Student',
            email='test@test.com',
            role='student'
        )
        student.set_password('password')
        db.session.add(student)
        db.session.commit()
    
    # Login
    client.post('/login', data={
        'matric_no': 'TEST001',
        'password': 'password'
    })
    
    # Make API request
    response = client.post('/api/predict',
                          json=sample_features,
                          content_type='application/json')
    
    assert response.status_code == 200, "API should return 200"
    data = response.get_json()
    assert data['success'] == True, "API should indicate success"
    assert 'result' in data, "API should return result"


def test_feature_ranges(client):
    """Test that feature validation works"""
    # Test attendance out of range
    invalid_features = {
        'study_hours': 5.0,
        'attendance': 150.0,  # Invalid: > 100
        'sleep_hours': 7.0,
        'past_grade': 70.0,
        'assignments_avg': 75.0,
        'participation': 7,
        'internet_access': 1
    }
    
    # Create and login test student
    with app.app_context():
        student = Student(
            matric_no='TEST002',
            name='Test Student 2',
            email='test2@test.com',
            role='student'
        )
        student.set_password('password')
        db.session.add(student)
        db.session.commit()
    
    client.post('/login', data={
        'matric_no': 'TEST002',
        'password': 'password'
    })
    
    # Test with invalid attendance
    response = client.post('/student/predict',
                          data=invalid_features,
                          follow_redirects=True)
    
    assert response.status_code == 200
    assert b'Attendance must be between 0 and 100' in response.data or b'Invalid' in response.data


def test_database_prediction_storage(client, sample_features):
    """Test that predictions are stored in database"""
    with app.app_context():
        # Create test student
        student = Student(
            matric_no='TEST003',
            name='Test Student 3',
            email='test3@test.com',
            role='student'
        )
        student.set_password('password')
        db.session.add(student)
        db.session.commit()
        student_id = student.id
        
        # Login
        client.post('/login', data={
            'matric_no': 'TEST003',
            'password': 'password'
        })
        
        # Make prediction
        response = client.post('/student/predict',
                              data=sample_features,
                              follow_redirects=True)
        
        # Check database
        prediction = Prediction.query.filter_by(student_id=student_id).first()
        assert prediction is not None, "Prediction should be stored in database"
        assert prediction.matric_no == 'TEST003'
        assert prediction.predicted_label in ['Fail', 'Pass', 'Distinction']


def test_bulk_import_validation():
    """Test bulk import with invalid data"""
    # This would test the import functionality
    # Implementation depends on having test Excel files
    pass


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
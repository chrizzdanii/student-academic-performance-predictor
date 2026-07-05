"""
Generate sample student data for testing bulk import
Run this script to create template_students.xlsx with 50 sample records
"""
import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_sample_students(n=50):
    """Generate n sample student records"""
    data = []
    
    # Nigerian names for realism
    first_names = [
        'Chioma', 'Ibrahim', 'Blessing', 'Oluwaseun', 'Fatima', 'Chinedu', 'Aisha', 
        'Emeka', 'Zainab', 'Tunde', 'Amarachi', 'Yusuf', 'Ngozi', 'Abdullahi', 'Chiamaka',
        'Musa', 'Ifunanya', 'Hassan', 'Adaeze', 'Suleiman', 'Nneka', 'Mohammed', 'Oge',
        'Aliyu', 'Ebere', 'Umar', 'Ezinne', 'Abubakar', 'Amara', 'Sadiq'
    ]
    
    last_names = [
        'Okoro', 'Bello', 'Eze', 'Adeleke', 'Okafor', 'Ahmed', 'Okonkwo', 'Ibrahim',
        'Nwosu', 'Aliyu', 'Onyeka', 'Mohammed', 'Chukwu', 'Hassan', 'Igwe', 'Musa',
        'Obasi', 'Yusuf', 'Udeh', 'Suleiman', 'Nnamdi', 'Usman', 'Ebuka', 'Sadiq'
    ]
    
    for i in range(1, n + 1):
        # Generate matric number
        matric_no = f'DU/CSC/21/{i:03d}'
        
        # Generate correlated features for realistic patterns
        # Better students tend to have higher attendance, study more, etc.
        
        # Generate a "student quality" latent variable (0-1)
        quality = np.random.beta(5, 2)  # Skewed towards higher values
        
        # Generate features based on quality with some noise
        study_hours = max(0, min(20, np.random.normal(quality * 10 + 5, 3)))
        attendance = max(40, min(100, np.random.normal(quality * 30 + 70, 10)))
        sleep_hours = max(4, min(10, np.random.normal(7, 1.5)))
        past_grade = max(30, min(95, np.random.normal(quality * 30 + 50, 12)))
        assignments_avg = max(35, min(98, np.random.normal(quality * 35 + 50, 13)))
        participation = max(1, min(10, int(np.random.normal(quality * 5 + 4, 2))))
        
        # Internet access - 70% have it, correlated slightly with quality
        internet_access = 1 if (random.random() < (0.6 + quality * 0.3)) else 0
        
        # Hostel resident - 60% are residents
        hostel_resident = 1 if random.random() < 0.6 else 0
        
        data.append({
            'Matric_No': matric_no,
            'study_hours': round(study_hours, 1),
            'attendance': round(attendance, 1),
            'sleep_hours': round(sleep_hours, 1),
            'past_grade': round(past_grade, 1),
            'assignments_avg': round(assignments_avg, 1),
            'participation': participation,
            'internet_access': internet_access,
            'hostel_resident': hostel_resident
        })
    
    return pd.DataFrame(data)


def generate_template_file():
    """Generate a small template file with instructions"""
    template_data = {
        'Matric_No': ['DU/CSC/21/001', 'DU/CSC/21/002', 'DU/CSC/21/003'],
        'study_hours': [5.0, 3.5, 7.0],
        'attendance': [85.0, 70.0, 95.0],
        'sleep_hours': [7.0, 6.0, 8.0],
        'past_grade': [65.0, 55.0, 80.0],
        'assignments_avg': [70.0, 60.0, 85.0],
        'participation': [7, 5, 9],
        'internet_access': [1, 0, 1],
        'hostel_resident': [1, 0, 1]
    }
    
    df = pd.DataFrame(template_data)
    
    # Save template
    with pd.ExcelWriter('template_students.xlsx', engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Template', index=False)
        
    print("✓ Created template_students.xlsx (3 sample rows)")


def generate_large_sample():
    """Generate a larger sample file with 50 students"""
    df = generate_sample_students(50)
    
    # Save to Excel
    with pd.ExcelWriter('sample_50_students.xlsx', engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Students', index=False)
    
    print(f"✓ Created sample_50_students.xlsx ({len(df)} student records)")
    
    # Also save as CSV
    df.to_csv('sample_50_students.csv', index=False)
    print(f"✓ Created sample_50_students.csv ({len(df)} student records)")
    
    # Print statistics
    print("\nDataset Statistics:")
    print(f"  Study Hours: {df['study_hours'].mean():.1f} ± {df['study_hours'].std():.1f}")
    print(f"  Attendance: {df['attendance'].mean():.1f} ± {df['attendance'].std():.1f}%")
    print(f"  Sleep Hours: {df['sleep_hours'].mean():.1f} ± {df['sleep_hours'].std():.1f}")
    print(f"  Past Grade: {df['past_grade'].mean():.1f} ± {df['past_grade'].std():.1f}")
    print(f"  Assignments Avg: {df['assignments_avg'].mean():.1f} ± {df['assignments_avg'].std():.1f}")
    print(f"  Internet Access: {df['internet_access'].sum()} students ({df['internet_access'].mean()*100:.0f}%)")
    print(f"  Hostel Resident: {df['hostel_resident'].sum()} students ({df['hostel_resident'].mean()*100:.0f}%)")


def generate_test_cases():
    """Generate test files with edge cases"""
    # File with invalid data
    invalid_data = {
        'Matric_No': ['TEST001', 'TEST002', 'TEST003'],
        'study_hours': [5.0, -2.0, 7.0],  # Negative study hours
        'attendance': [85.0, 150.0, 95.0],  # Attendance > 100
        'sleep_hours': [7.0, 6.0, 8.0],
        'past_grade': [65.0, 55.0, 80.0],
        'assignments_avg': [70.0, 60.0, 85.0],
        'participation': [7, 15, 9],  # Participation > 10
        'internet_access': [1, 0, 1],
        'hostel_resident': [1, 0, 1]
    }
    
    df_invalid = pd.DataFrame(invalid_data)
    df_invalid.to_excel('test_invalid_data.xlsx', index=False)
    print("✓ Created test_invalid_data.xlsx (contains validation errors)")


if __name__ == '__main__':
    print("Generating sample data files...\n")
    
    # Generate template
    generate_template_file()
    
    # Generate large sample
    generate_large_sample()
    
    # Generate test files
    generate_test_cases()
    
    print("\n" + "="*60)
    print("✓ All sample files generated successfully!")
    print("="*60)
    print("\nGenerated files:")
    print("  1. template_students.xlsx - Small template with 3 rows")
    print("  2. sample_50_students.xlsx - 50 realistic student records")
    print("  3. sample_50_students.csv - Same data in CSV format")
    print("  4. test_invalid_data.xlsx - Test file with validation errors")
    print("\nUse these files to test the bulk import functionality.")

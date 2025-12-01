"""
Test Model Quality - Speaker Verification Discrimination Test

This script tests if your model can distinguish between:
1. Same user (should ACCEPT with high similarity)
2. Different users (should REJECT with low similarity)
3. Opposite gender (should REJECT with very low similarity)

Usage:
    python test_model_quality.py

Returns:
    - If different users get cosine > 0.80: MODEL IS NOT DISCRIMINATIVE ENOUGH
    - If opposite gender gets cosine > 0.70: MODEL NEEDS RETRAINING
"""

import requests
import os
import sys

API_BASE = "http://localhost:8000"


def test_login(user_id, wav_file):
    """Test login and return similarity scores."""
    if not os.path.exists(wav_file):
        return None
    
    with open(wav_file, 'rb') as f:
        files = {
            'user_id': (None, user_id),
            'file': ('test.wav', f, 'audio/wav')
        }
        try:
            resp = requests.post(f"{API_BASE}/login", files=files, timeout=10)
            if resp.ok:
                return resp.json()
        except Exception as e:
            print(f"Error: {e}")
    return None


def diagnose_model():
    """
    Diagnostic test to check if model embeddings are discriminative.
    
    You need to:
    1. Register at least 2 users (e.g., male_user, female_user)
    2. Have test voice samples ready
    """
    print("="*70)
    print("MODEL QUALITY DIAGNOSTIC TEST")
    print("="*70)
    print("\nThis test will help identify if your model needs retraining.\n")
    
    # Example test cases - UPDATE THESE WITH YOUR ACTUAL FILES
    test_cases = [
        {
            "user_id": "male_user_A",
            "same_user_files": [
                "samples/male_A_1.wav",  # Replace with your files
                "samples/male_A_2.wav",
            ],
            "different_user_files": [
                "samples/male_B.wav",    # Different male user
            ],
            "opposite_gender_files": [
                "samples/female.wav",    # Female voice
            ]
        }
    ]
    
    print("\n🔍 INSTRUCTIONS:")
    print("1. Register a test user via Streamlit")
    print("2. Update this script with your actual WAV file paths")
    print("3. Run this script again\n")
    
    # Check if API is running
    try:
        resp = requests.get(f"{API_BASE}/docs", timeout=5)
        print("✅ API is running")
    except:
        print("❌ API is NOT running. Start it with:")
        print("   .\\  .venv\\Scripts\\python -m uvicorn api.main:app --reload\n")
        return
    
    for test in test_cases:
        user_id = test["user_id"]
        print(f"\n{'='*70}")
        print(f"Testing user: {user_id}")
        print(f"{'='*70}\n")
        
        # Test same user (should have HIGH similarity)
        print("🔹 SAME USER TESTS (Should ACCEPT):")
        same_user_scores = []
        for wav in test["same_user_files"]:
            result = test_login(user_id, wav)
            if result:
                cos = result.get('cosine_similarity', 0)
                dist = result.get('euclidean_distance', 0)
                accepted = result.get('accepted', False)
                same_user_scores.append(cos)
                
                status = "✅ PASS" if accepted else "❌ FAIL"
                print(f"{status} | Cosine: {cos:.4f}, Distance: {dist:.4f}")
        
        # Test different user (should have LOW similarity)
        print("\n🔹 DIFFERENT USER TESTS (Should REJECT):")
        diff_user_scores = []
        for wav in test["different_user_files"]:
            result = test_login(user_id, wav)
            if result:
                cos = result.get('cosine_similarity', 0)
                dist = result.get('euclidean_distance', 0)
                accepted = result.get('accepted', False)
                diff_user_scores.append(cos)
                
                status = "✅ PASS" if not accepted else "❌ FAIL (SECURITY RISK!)"
                print(f"{status} | Cosine: {cos:.4f}, Distance: {dist:.4f}")
        
        # Test opposite gender (should have VERY LOW similarity)
        print("\n🔹 OPPOSITE GENDER TESTS (Should REJECT):")
        gender_scores = []
        for wav in test["opposite_gender_files"]:
            result = test_login(user_id, wav)
            if result:
                cos = result.get('cosine_similarity', 0)
                dist = result.get('euclidean_distance', 0)
                accepted = result.get('accepted', False)
                gender_scores.append(cos)
                
                status = "✅ PASS" if not accepted else "❌ FAIL (MAJOR SECURITY RISK!)"
                print(f"{status} | Cosine: {cos:.4f}, Distance: {dist:.4f}")
        
        # Diagnosis
        print(f"\n{'='*70}")
        print("DIAGNOSIS:")
        print(f"{'='*70}\n")
        
        if diff_user_scores and max(diff_user_scores) > 0.80:
            print("❌ MODEL IS NOT DISCRIMINATIVE ENOUGH")
            print(f"   Different users getting similarity: {max(diff_user_scores):.4f}")
            print("   → SOLUTION: Retrain with larger dataset (VoxCeleb1)")
        
        if gender_scores and max(gender_scores) > 0.70:
            print("❌ GENDER DISCRIMINATION IS POOR")
            print(f"   Opposite gender getting similarity: {max(gender_scores):.4f}")
            print("   → SOLUTION: Retrain with diverse dataset")
        
        if same_user_scores and min(same_user_scores) < 0.85:
            print("⚠️  GENUINE USER REJECTION RISK")
            print(f"   Same user getting low similarity: {min(same_user_scores):.4f}")
            print("   → SOLUTION: Use threshold 0.80 instead of 0.85")
        
        if (diff_user_scores and max(diff_user_scores) < 0.75 and
            gender_scores and max(gender_scores) < 0.60):
            print("✅ MODEL APPEARS TO BE DISCRIMINATIVE")
            print("   → Current thresholds (0.85 cosine, 0.35 distance) should work")
            print("   → If still accepting wrong voices, tighten to 0.90 cosine, 0.25 distance")


if __name__ == "__main__":
    print(__doc__)
    diagnose_model()

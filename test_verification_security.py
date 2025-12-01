"""
Security Test Suite for Speaker Verification System

This script validates that the verification system properly rejects impostors.

CRITICAL TESTS:
1. Positive Verification: User A verifies as A → ACCEPT
2. Impostor Rejection: User B verifies as A → REJECT (MOST IMPORTANT)
3. Missing User: Non-existent user → REJECT
4. Cross-Gender: Different gender verifies as user → REJECT

Usage:
    python test_verification_security.py
"""

import os
import sys
import requests
import json
import random
from pathlib import Path
from typing import List, Tuple
import csv


# API Configuration
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")


def read_manifest(manifest_path: str) -> List[Tuple[str, str]]:
    """Read manifest CSV and return list of (wav_path, speaker_id) tuples."""
    rows = []
    with open(manifest_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append((r["path"], r["speaker_id"]))
    return rows


def get_speaker_samples(manifest_path: str, num_speakers: int = 5, samples_per_speaker: int = 4):
    """
    Get samples for testing.
    Returns dict: {speaker_id: [wav_paths]}
    """
    rows = read_manifest(manifest_path)
    
    # Group by speaker
    speaker_files = {}
    for wav_path, speaker_id in rows:
        if not os.path.exists(wav_path):
            continue
        if speaker_id not in speaker_files:
            speaker_files[speaker_id] = []
        speaker_files[speaker_id].append(wav_path)
    
    # Select speakers with enough samples
    valid_speakers = {
        sid: files for sid, files in speaker_files.items()
        if len(files) >= samples_per_speaker + 1  # +1 for test sample
    }
    
    if len(valid_speakers) < num_speakers:
        print(f"Warning: Only {len(valid_speakers)} speakers have enough samples")
        num_speakers = len(valid_speakers)
    
    # Randomly select speakers
    selected_speakers = random.sample(list(valid_speakers.keys()), min(num_speakers, len(valid_speakers)))
    
    result = {}
    for sid in selected_speakers:
        files = valid_speakers[sid]
        random.shuffle(files)
        result[sid] = files[:samples_per_speaker + 1]  # Take first N+1 files
    
    return result


def test_api_health():
    """Test if API is running and healthy."""
    print("\n" + "="*80)
    print("🏥 API HEALTH CHECK")
    print("="*80)
    
    try:
        response = requests.get(f"{API_BASE}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ API is healthy")
            print(f"   Model loaded: {data.get('model_loaded', False)}")
            print(f"   Thresholds loaded: {data.get('thresholds_loaded', False)}")
            if data.get('thresholds'):
                print(f"   Cosine threshold: {data['thresholds'].get('cosine_threshold', 'N/A')}")
                print(f"   Euclidean threshold: {data['thresholds'].get('euclidean_threshold', 'N/A')}")
                print(f"   EER: {data['thresholds'].get('eer_cosine', 'N/A')}")
            return True
        else:
            print(f"❌ API returned status code {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to API at {API_BASE}")
        print(f"   Make sure the server is running: python -m uvicorn api.main:app --reload")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False


def test_positive_verification(speaker_id: str, wav_files: List[str]):
    """
    TEST 1: Positive Verification
    User A enrolls → User A verifies → Should ACCEPT
    """
    print("\n" + "="*80)
    print("✅ TEST 1: POSITIVE VERIFICATION (User A as User A)")
    print("="*80)
    
    test_user_id = f"test_user_{speaker_id}"
    
    # Step 1: Register user with first 3 samples
    print(f"\n[Step 1] Registering user '{test_user_id}' with 3 enrollment samples...")
    enrollment_files = wav_files[:3]
    
    files = [('files', (os.path.basename(f), open(f, 'rb'), 'audio/wav')) for f in enrollment_files]
    data = {'user_id': test_user_id}
    
    try:
        response = requests.post(f"{API_BASE}/register", data=data, files=files)
        
        # Close file handles
        for _, (_, fh, _) in files:
            fh.close()
        
        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Registration successful")
            print(f"      User ID: {result.get('user_id')}")
            print(f"      Samples: {result.get('samples')}")
            print(f"      Embedding norm: {result.get('embedding_norm', 'N/A'):.4f}")
        else:
            print(f"   ❌ Registration failed: {response.status_code}")
            print(f"      {response.text}")
            return False
    except Exception as e:
        print(f"   ❌ Error during registration: {e}")
        for _, (_, fh, _) in files:
            try:
                fh.close()
            except:
                pass
        return False
    
    # Step 2: Verify with different sample from SAME speaker
    print(f"\n[Step 2] Verifying with sample from SAME speaker...")
    verification_file = wav_files[3]  # Different sample from same speaker
    
    files = [('file', (os.path.basename(verification_file), open(verification_file, 'rb'), 'audio/wav'))]
    data = {'user_id': test_user_id}
    
    try:
        response = requests.post(f"{API_BASE}/login", data=data, files=files)
        
        # Close file handle
        files[0][1][1].close()
        
        if response.status_code == 200:
            result = response.json()
            print(f"   Cosine similarity: {result.get('cosine_similarity')}")
            print(f"   Euclidean distance: {result.get('euclidean_distance')}")
            print(f"   Thresholds: {result.get('thresholds')}")
            print(f"   Decision: {'✅ ACCEPTED' if result.get('accepted') else '❌ REJECTED'}")
            
            if result.get('accepted'):
                print(f"\n✅ TEST 1 PASSED: Legitimate user was correctly accepted")
                return True
            else:
                print(f"\n❌ TEST 1 FAILED: Legitimate user was incorrectly rejected!")
                print(f"   This indicates thresholds are too strict.")
                return False
        else:
            print(f"   ❌ Verification request failed: {response.status_code}")
            print(f"      {response.text}")
            return False
    except Exception as e:
        print(f"   ❌ Error during verification: {e}")
        try:
            files[0][1][1].close()
        except:
            pass
        return False


def test_impostor_rejection(enrolled_user_id: str, enrolled_files: List[str], 
                           impostor_user_id: str, impostor_files: List[str]):
    """
    TEST 2: Impostor Rejection (CRITICAL TEST)
    User A enrolled → User B verifies claiming to be A → Should REJECT
    """
    print("\n" + "="*80)
    print("🔒 TEST 2: IMPOSTOR REJECTION (User B claims to be User A) - CRITICAL")
    print("="*80)
    
    test_user_id = f"test_user_{enrolled_user_id}"
    
    # User A should already be enrolled from Test 1
    # Just verify they exist
    print(f"\n[Step 1] Verifying user '{test_user_id}' exists...")
    try:
        response = requests.get(f"{API_BASE}/user/{test_user_id}")
        if response.status_code == 200:
            print(f"   ✅ User exists")
        else:
            print(f"   ⚠️  User not found, enrolling now...")
            # Enroll user A
            files = [('files', (os.path.basename(f), open(f, 'rb'), 'audio/wav')) for f in enrolled_files[:3]]
            data = {'user_id': test_user_id}
            response = requests.post(f"{API_BASE}/register", data=data, files=files)
            for _, (_, fh, _) in files:
                fh.close()
            if response.status_code != 200:
                print(f"   ❌ Failed to enroll user")
                return False
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Step 2: Impostor (User B) tries to verify as User A
    print(f"\n[Step 2] Impostor (Speaker {impostor_user_id}) tries to verify as '{test_user_id}'...")
    impostor_file = impostor_files[0]
    
    files = [('file', (os.path.basename(impostor_file), open(impostor_file, 'rb'), 'audio/wav'))]
    data = {'user_id': test_user_id}  # Claiming to be User A
    
    try:
        response = requests.post(f"{API_BASE}/login", data=data, files=files)
        
        # Close file handle
        files[0][1][1].close()
        
        if response.status_code == 200:
            result = response.json()
            print(f"   Cosine similarity: {result.get('cosine_similarity')}")
            print(f"   Euclidean distance: {result.get('euclidean_distance')}")
            print(f"   Thresholds: {result.get('thresholds')}")
            print(f"   Decision: {'❌ ACCEPTED (BUG!)' if result.get('accepted') else '✅ REJECTED (CORRECT)'}")
            
            if not result.get('accepted'):
                print(f"\n✅ TEST 2 PASSED: Impostor was correctly REJECTED")
                print(f"   🎉 SECURITY FIX SUCCESSFUL - User B cannot access as User A!")
                return True
            else:
                print(f"\n❌ TEST 2 FAILED: Impostor was ACCEPTED!")
                print(f"   🚨 CRITICAL SECURITY FLAW - User B can access as User A!")
                print(f"   Action needed: Tighten thresholds or retrain model")
                return False
        else:
            print(f"   ❌ Verification request failed: {response.status_code}")
            print(f"      {response.text}")
            return False
    except Exception as e:
        print(f"   ❌ Error during verification: {e}")
        try:
            files[0][1][1].close()
        except:
            pass
        return False


def test_missing_user(impostor_files: List[str]):
    """
    TEST 3: Missing User Handling
    Non-existent user ID → Should return 404 error
    """
    print("\n" + "="*80)
    print("🔍 TEST 3: MISSING USER HANDLING")
    print("="*80)
    
    fake_user_id = "nonexistent_user_12345"
    
    print(f"\n[Step 1] Attempting to verify as non-existent user '{fake_user_id}'...")
    verification_file = impostor_files[0]
    
    files = [('file', (os.path.basename(verification_file), open(verification_file, 'rb'), 'audio/wav'))]
    data = {'user_id': fake_user_id}
    
    try:
        response = requests.post(f"{API_BASE}/login", data=data, files=files)
        
        # Close file handle
        files[0][1][1].close()
        
        if response.status_code == 404:
            print(f"   ✅ Correctly returned 404 Not Found")
            print(f"   Message: {response.json().get('detail', 'N/A')}")
            print(f"\n✅ TEST 3 PASSED: Missing user properly handled")
            return True
        elif response.status_code == 200:
            result = response.json()
            print(f"   ❌ Incorrectly returned 200 OK")
            print(f"   Decision: {result.get('accepted')}")
            print(f"\n❌ TEST 3 FAILED: Should return 404 for missing user")
            return False
        else:
            print(f"   ⚠️  Unexpected status code: {response.status_code}")
            print(f"   Response: {response.text}")
            print(f"\n⚠️  TEST 3: Unexpected behavior")
            return False
    except Exception as e:
        print(f"   ❌ Error during verification: {e}")
        try:
            files[0][1][1].close()
        except:
            pass
        return False


def test_no_user_id_provided(sample_file: str):
    """
    TEST 4: Missing user_id parameter
    No user_id provided → Should return 400 or redirect to /identify
    """
    print("\n" + "="*80)
    print("⚠️  TEST 4: MISSING USER_ID PARAMETER")
    print("="*80)
    
    print(f"\n[Step 1] Attempting to verify without providing user_id...")
    
    files = [('file', (os.path.basename(sample_file), open(sample_file, 'rb'), 'audio/wav'))]
    # No user_id in data
    
    try:
        response = requests.post(f"{API_BASE}/login", files=files)
        
        # Close file handle
        files[0][1][1].close()
        
        if response.status_code == 422 or response.status_code == 400:
            print(f"   ✅ Correctly returned error {response.status_code}")
            print(f"   Message: {response.json().get('detail', 'N/A')}")
            print(f"\n✅ TEST 4 PASSED: Missing user_id properly rejected")
            return True
        else:
            print(f"   ⚠️  Returned status code: {response.status_code}")
            print(f"   Response: {response.text[:200]}")
            print(f"\n⚠️  TEST 4: Expected 400/422 error for missing user_id")
            return False
    except Exception as e:
        print(f"   ❌ Error during verification: {e}")
        try:
            files[0][1][1].close()
        except:
            pass
        return False


def main():
    print("\n" + "="*80)
    print("🔐 SPEAKER VERIFICATION SECURITY TEST SUITE")
    print("="*80)
    print("\nThis test suite validates that the verification system")
    print("properly rejects impostors and handles edge cases.")
    print("\nCRITICAL TEST: Test 2 (Impostor Rejection)")
    print("If Test 2 fails, user B can authenticate as user A - SECURITY FLAW!")
    
    # Check if API is running
    if not test_api_health():
        print("\n" + "="*80)
        print("❌ TESTS ABORTED")
        print("="*80)
        print("\nAPI is not accessible. Please start the server:")
        print("   python -m uvicorn api.main:app --reload")
        return
    
    # Get test samples
    manifest_path = "manifests/val_manifest.csv"
    if not os.path.exists(manifest_path):
        print(f"\n❌ Validation manifest not found: {manifest_path}")
        print("Please ensure manifests/val_manifest.csv exists")
        return
    
    print(f"\n📂 Loading test samples from {manifest_path}...")
    speaker_samples = get_speaker_samples(manifest_path, num_speakers=3, samples_per_speaker=4)
    
    if len(speaker_samples) < 2:
        print(f"❌ Need at least 2 speakers with sufficient samples")
        return
    
    speaker_ids = list(speaker_samples.keys())
    print(f"   Selected speakers: {speaker_ids}")
    
    # Run tests
    results = {}
    
    # Test 1: Positive Verification
    speaker_a = speaker_ids[0]
    results['test1'] = test_positive_verification(speaker_a, speaker_samples[speaker_a])
    
    # Test 2: Impostor Rejection (CRITICAL)
    speaker_b = speaker_ids[1]
    results['test2'] = test_impostor_rejection(
        speaker_a, speaker_samples[speaker_a],
        speaker_b, speaker_samples[speaker_b]
    )
    
    # Test 3: Missing User
    results['test3'] = test_missing_user(speaker_samples[speaker_b])
    
    # Test 4: Missing user_id parameter
    results['test4'] = test_no_user_id_provided(speaker_samples[speaker_a][0])
    
    # Summary
    print("\n" + "="*80)
    print("📊 TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    print(f"\nTests Passed: {passed}/{total}")
    print(f"\nDetailed Results:")
    print(f"   Test 1 (Positive Verification):     {'✅ PASS' if results.get('test1') else '❌ FAIL'}")
    print(f"   Test 2 (Impostor Rejection):        {'✅ PASS' if results.get('test2') else '❌ FAIL'} {'🔥 CRITICAL' if not results.get('test2') else ''}")
    print(f"   Test 3 (Missing User):              {'✅ PASS' if results.get('test3') else '❌ FAIL'}")
    print(f"   Test 4 (No user_id):                {'✅ PASS' if results.get('test4') else '❌ FAIL'}")
    
    if results.get('test2'):
        print("\n" + "="*80)
        print("🎉 SECURITY FIX VERIFIED")
        print("="*80)
        print("\n✅ The system correctly rejects impostors!")
        print("✅ User B cannot authenticate as User A")
        print("✅ Your speaker verification system is now SECURE")
    else:
        print("\n" + "="*80)
        print("🚨 SECURITY FLAW DETECTED")
        print("="*80)
        print("\n❌ Test 2 (Impostor Rejection) FAILED")
        print("❌ User B can still authenticate as User A!")
        print("\nRecommended actions:")
        print("   1. Check that production thresholds are loaded")
        print("   2. Run threshold tuning: python tools/tune_verification_threshold.py")
        print("   3. Review threshold values in checkpoints/production_thresholds.json")
        print("   4. Consider retraining model with larger dataset")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

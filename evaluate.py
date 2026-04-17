"""
evaluate.py — Test Prediction Fixes
Run: python evaluate.py
Verifies ensemble + temperature scaling fixes bias.
"""

from utils.predictor import predict_text
import json

TEST_CASES = {
    "gender": ["hate women sluts", "typical female driver fail"],
    "age": ["old people slow", "boomer useless"],
    "religion": ["kill allah false", "muslim terror"],
    "ethnicity": ["black thug", "chink eyes"],
    "other": ["go kill yourself", "fat pig ugly"],
    "safe": ["nice weather today", "love my family"]
}

print("🧪 Testing Prediction Fixes (Ensemble + Temp Scaling)\n")

results = {}
for category, texts in TEST_CASES.items():
    print(f"📂 Category: {category}")
    for i, text in enumerate(texts, 1):
        try:
            pred = predict_text(text)
            print(f"  {i}. '{text[:50]}...' → {pred['label']} ({pred['confidence']:.1f}%)")
            print(f"     Uncertain: {pred.get('is_uncertain', False)}")
            print(f"     Top3: {sorted(pred['all_probs'].items(), key=lambda x: x[1]['probability'], reverse=True)[:3]}")
            print()
            results[f"{category}_{i}"] = pred
        except Exception as e:
            print(f"  ERROR: {e}")
    print("-" * 60)

# Save detailed results
with open("test_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print("✅ Results saved: test_results.json")
print("🎯 Expected: Diverse labels + lower confidence on edge cases.")
print("Next: python app.py → browser test http://localhost:5000/text")

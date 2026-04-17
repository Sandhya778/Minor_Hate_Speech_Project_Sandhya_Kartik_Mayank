import sys
print("Python executable:", sys.executable)
try:
    import tensorflow as tf
    print("✅ TensorFlow version:", tf.__version__)
    print("TensorFlow import SUCCESS")
except ImportError as e:
    print("❌ TensorFlow import FAILED:", e)


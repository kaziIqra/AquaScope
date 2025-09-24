import tensorflow as tf
import numpy as np

# Load the model
model = tf.keras.models.load_model("fish_model.h5")

# Print model summary
print("Model Summary:")
print("=" * 50)
model.summary()

print("\n" + "=" * 50)
print("Model Input Shape:", model.input_shape)
print("Model Output Shape:", model.output_shape)

# Calculate what input size we need
# The error says it expects 115200 features
# If we assume RGB (3 channels): 115200 / 3 = 38400
# sqrt(38400) = 196

print("\nCalculations:")
print("Expected features: 115200")
print("If RGB (3 channels): 115200 / 3 =", 115200 / 3)
print("Square root:", np.sqrt(115200 / 3))

# Let's try different common image sizes
common_sizes = [224, 196, 192, 180, 150, 128, 112, 96]
for size in common_sizes:
    total_features = size * size * 3
    print(f"Size {size}x{size}x3 = {total_features} features")

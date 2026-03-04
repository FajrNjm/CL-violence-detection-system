import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

model = load_model("models/MoBiLSTM_model.h5", compile=False)

# بيانات وهمية بنفس شكل الإدخال
X = np.random.rand(4, 16, 64, 64, 3).astype("float32")
y = tf.keras.utils.to_categorical(np.random.randint(0, 2, size=(4,)), num_classes=2)

# (اختياري) خليه يتعلم فقط الجزء الأخير بالبداية
for layer in model.layers:
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.fit(X, y, epochs=1, batch_size=2)
print("✅ Model can be fine-tuned (continued training is possible).")
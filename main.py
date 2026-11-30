import h5py
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers, models


# 1. Завантаження датасету Signs
def load_signs_dataset():
    train_dataset = h5py.File('train_signs.h5', 'r')
    X_train_orig = np.array(train_dataset['train_set_x'][:])
    Y_train_orig = np.array(train_dataset['train_set_y'][:])

    test_dataset = h5py.File('test_signs.h5', 'r')
    X_test_orig = np.array(test_dataset['test_set_x'][:])
    Y_test_orig = np.array(test_dataset['test_set_y'][:])

    classes = np.array(test_dataset['list_classes'][:])
    return X_train_orig, Y_train_orig, X_test_orig, Y_test_orig, classes


X_train_orig, Y_train_orig, X_test_orig, Y_test_orig, classes = (
    load_signs_dataset()
)

# 2. Попередня обробка даних
# Розгортаємо зображення (64, 64, 3) -> вектор (12288,) і нормалізуємо [0, 1]
X_train = X_train_orig.reshape(X_train_orig.shape[0], -1) / 255.0
X_test = X_test_orig.reshape(X_test_orig.shape[0], -1) / 255.0

# Перетворюємо мітки (0..5) у формат One-Hot Encoding (6 класів)
num_classes = len(classes)
Y_train = tf.keras.utils.to_categorical(Y_train_orig, num_classes)
Y_test = tf.keras.utils.to_categorical(Y_test_orig, num_classes)

print(f'Розмір X_train: {X_train.shape}, Y_train: {Y_train.shape}')
print(f'Розмір X_test: {X_test.shape}, Y_test: {Y_test.shape}')

# 3. Побудова багаторівневого MLP
model = models.Sequential([
    layers.Input(shape=(12288,)),
    layers.Dense(128, activation='relu'),  # 1-й прихований шар
    layers.Dense(64, activation='relu'),  # 2-й прихований шар
    layers.Dense(num_classes, activation='softmax'),  # Вихідний шар (6 класів)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

# 4. Навчання моделі
history = model.fit(
    X_train,
    Y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, Y_test),
    verbose=1,
)

# 5. Оцінка точності
train_loss, train_acc = model.evaluate(X_train, Y_train, verbose=0)
test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=0)
print(f'\nТочність на навчальній вибірці: {train_acc * 100:.2f}%')
print(f'Точність на тестовій вибірці: {test_acc * 100:.2f}%')

# 6. Візуалізація графіків втрат і точності (для звіту)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['loss'], label='Train Loss')
ax1.plot(history.history['val_loss'], label='Test Loss')
ax1.set_title('Функція втрат (Loss)')
ax1.set_xlabel('Епоха')
ax1.legend()
ax1.grid(True)

ax2.plot(history.history['accuracy'], label='Train Accuracy')
ax2.plot(history.history['val_accuracy'], label='Test Accuracy')
ax2.set_title('Точність (Accuracy)')
ax2.set_xlabel('Епоха')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# 7. Приклад розпізнавання на тестових зображеннях
predictions = np.argmax(model.predict(X_test[:8]), axis=1)
plt.figure(figsize=(12, 4))
for i in range(8):
    plt.subplot(2, 4, i + 1)
    plt.imshow(X_test_orig[i])
    plt.title(f'Прогноз: {predictions[i]} (Факт: {Y_test_orig[i]})')
    plt.axis('off')
plt.tight_layout()
plt.show()
import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(num_classes, img_size=(224, 224), weights='imagenet', learning_rate=1e-4):
    """
    Builds the EfficientNetB7 model for eye disease classification.
    """
    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    
    # Load EfficientNetB7 pre-trained on ImageNet
    # include_top=False removes the final classification layer
    base_model = tf.keras.applications.EfficientNetB7(
        include_top=False,
        weights=weights,
        input_tensor=inputs
    )
    
    # Freeze the base model to prevent destroying pretrained weights during initial training
    base_model.trainable = False
    
    # Rebuild top
    x = layers.GlobalAveragePooling2D()(base_model.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax', name="classification_head")(x)
    
    model = models.Model(inputs, outputs, name="EfficientNetB7_EyeDisease")
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model

def unfreeze_model(model, learning_rate=1e-5):
    """
    Unfreezes the base model for fine-tuning.
    """
    # Unfreeze all layers
    for layer in model.layers:
        layer.trainable = True
        
    # Recompile with a lower learning rate
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    return model

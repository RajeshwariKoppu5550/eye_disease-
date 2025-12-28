import os
import argparse
import tensorflow as tf
import matplotlib.pyplot as plt
from data_loader import build_data_generators, get_class_indices
from model import build_model, unfreeze_model

def train(args):
    # Create directories if not exist
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    # 1. Data Loading
    print("Loading data...")
    train_gen, val_gen = build_data_generators(
        args.data_dir, 
        img_size=(args.img_size, args.img_size),
        batch_size=args.batch_size
    )
    
    num_classes = len(get_class_indices(train_gen))
    print(f"Detected {num_classes} classes: {list(get_class_indices(train_gen).keys())}")

    # 2. Model Building
    print("Building model...")
    model = build_model(num_classes, img_size=(args.img_size, args.img_size), learning_rate=args.lr)
    model.summary()

    # 3. Callbacks
    checkpoint_path = os.path.join(args.output_dir, "best_model.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_loss'),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    ]

    # 4. Training (Transfer Learning Phase)
    print("Starting initial training (frozen base)...")
    history_frozen = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs_frozen,
        callbacks=callbacks
    )

    # 5. Fine-tuning
    if args.fine_tune:
        print("Unfreezing model for fine-tuning...")
        model = unfreeze_model(model, learning_rate=args.lr / 10)
        
        history_finetune = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.epochs_finetune,
            callbacks=callbacks
        )
        
        # Combine histories for plotting might be complex due to separate objects, for now just plot separately or last one
        
    # 6. Save Final Model
    final_model_path = os.path.join(args.output_dir, "final_model.keras")
    model.save(final_model_path)
    print(f"Model saved to {final_model_path}")
    
    # 7. Plotting
    plot_history(history_frozen, args.output_dir, "frozen")
    if args.fine_tune and 'history_finetune' in locals():
        plot_history(history_finetune, args.output_dir, "finetune")

def plot_history(history, output_dir, suffix):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    epochs = range(len(acc))

    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'b', label='Training acc')
    plt.plot(epochs, val_acc, 'r', label='Validation acc')
    plt.title(f'Training and validation accuracy ({suffix})')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'b', label='Training loss')
    plt.plot(epochs, val_loss, 'r', label='Validation loss')
    plt.title(f'Training and validation loss ({suffix})')
    plt.legend()
    
    plt.savefig(os.path.join(output_dir, f"history_{suffix}.png"))
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs_frozen", type=int, default=10)
    parser.add_argument("--epochs_finetune", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fine_tune", action="store_true", help="Enable fine-tuning")
    
    args = parser.parse_args()
    train(args)

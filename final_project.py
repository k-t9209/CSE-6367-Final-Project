import os
import time
from datetime import timedelta
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# US currency coin class names
COIN_CLASS_NAMES = ["Penny", "Nickel", "Dime", "Quarter"]

# US currency dollar bill class names
DOLLAR_BILL_CLASS_NAMES = ["1_Dollar", "2_Dollar", "5_Dollar", "10_Dollar", "50_Dollar", "100_Dollar"]

# Map each class name to its numeric value
CLASS_VALUES = {
    "Penny": 0.01,
    "Nickel": 0.05,
    "Dime": 0.10,
    "Quarter": 0.25,
    "1_Dollar": 1.00,
    "2_Dollar": 2.00,
    "5_Dollar": 5.00,
    "10_Dollar": 10.00,
    "50_Dollar": 50.00,
    "100_Dollar": 100.00
}

# Define paths to the dataset folders for each of the two CNN models
DATASET_DIRECTORY = "dataset"

COIN_DATASET = os.path.join(DATASET_DIRECTORY, "us_coins_dataset")
DOLLAR_BILL_DATASET = os.path.join(DATASET_DIRECTORY, "us_dollar_bills_dataset")

# Output file paths where trained CNN models will be saved
COIN_MODEL_PATH = "us_currency_coins_cnn_saved_model.h5"
DOLLAR_BILL_MODEL_PATH = "us_currency_dollar_bills_cnn_saved_model.h5"

def create_data_augmentation_generators(dataset_directory, target_size):
    # Define paths to training and validation folders
    train_directory = os.path.join(dataset_directory, "train")
    validation_directory = os.path.join(dataset_directory, "validation")
    
    # Data augmentation for training set
    training_data_augmentation_generator = ImageDataGenerator(
        rescale=(1.0 / 255.0),        # Scale raw pixel values from [0, 255] to [0, 1]
        rotation_range=10,            # Random rotation up to 10 degrees
        width_shift_range=0.1,        # Random horizontal shifts
        height_shift_range=0.1,       # Random vertical shifts
        shear_range=0.1,              # Random shear
        zoom_range=0.1,               # Random zoom
        channel_shift_range=10,       # Random shifts of values in each of the R, G, and B channels
        horizontal_flip=True          # Random horizontal flips
    )

    # No data augmentation for validation set, only rescaling
    validation_data_augmentation_generator = ImageDataGenerator(
        rescale=(1.0 / 255.0)
    )

    # Load the training images directly from their directories
    train_generator = training_data_augmentation_generator.flow_from_directory(
        train_directory,
        target_size=target_size,
        batch_size=32,
        class_mode="categorical",
        shuffle=True
    )

    # Load validation images
    validation_generator = validation_data_augmentation_generator.flow_from_directory(
        validation_directory,
        target_size=target_size,
        batch_size=32,
        class_mode="categorical",
        shuffle=False
    )

    return train_generator, validation_generator

def build_cnn(input_shape, num_of_classes):
    # Create CNN model
    model = models.Sequential()

    # First layer
    model.add(layers.Conv2D(filters=128, kernel_size=(5, 5), activation="relu", padding="same", input_shape=input_shape))

    # Second layer
    model.add(layers.MaxPooling2D(pool_size=(2, 2), strides=2))

    # Third layer
    model.add(layers.Conv2D(filters=128, kernel_size=(5, 5), activation="relu", padding="same"))

    # Fourth layer
    model.add(layers.MaxPooling2D(pool_size=(2, 2), strides=2))

    # Fifth layer
    model.add(layers.Conv2D(filters=256, kernel_size=(5, 5), activation="relu", padding="same"))

    # Sixth layer
    model.add(layers.MaxPooling2D(pool_size=(2, 2), strides=2))

    # Seventh Layer:
    # Flatten the feature maps to feed into dense (fully connected) layers
    model.add(layers.Flatten())

    # Eighth Layer: fully connected layer
    model.add(layers.Dense(units=256, activation="relu"))

    # Ninth Layer: fully connected layer
    model.add(layers.Dense(units=128, activation="relu"))

    # Tenth Layer: output layer with softmax for multi-class classification
    model.add(layers.Dense(units=num_of_classes, activation="softmax"))

    # Compile the model with an optimizer and loss function
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

def train_and_save_models():
    # Train the coin recognition CNN model
    coin_cnn_train_start_time = time.time()

    coin_train_generator, coin_validation_generator = create_data_augmentation_generators(COIN_DATASET, (64, 64)) # Coin images: 64x64
    coin_cnn_model = build_cnn((64, 64, 3), len(COIN_CLASS_NAMES))
    coin_cnn_model.fit(coin_train_generator, epochs=30, validation_data=coin_validation_generator) # Train for 30 epochs
    coin_cnn_model.save(COIN_MODEL_PATH)  # Save trained model to file

    coin_cnn_train_end_time = time.time()
    coin_cnn_training_time = coin_cnn_train_end_time - coin_cnn_train_start_time
    coin_cnn_training_formatted_time = str(timedelta(seconds=int(coin_cnn_training_time)))
    print(f"Coin model training completed in {coin_cnn_training_formatted_time} (hh:mm:ss).")

    #  Train the dollar bill recognition CNN model
    dollar_bill_train_start_time = time.time()

    dollar_bill_train_generator, dollar_bill_validation_generator = create_data_augmentation_generators(DOLLAR_BILL_DATASET, (54, 128)) # Dollar bill images: 128x54
    dollar_bill_cnn_model = build_cnn((54, 128, 3), len(DOLLAR_BILL_CLASS_NAMES))
    dollar_bill_cnn_model.fit(dollar_bill_train_generator, epochs=30, validation_data=dollar_bill_validation_generator) # Train for 30 epochs
    dollar_bill_cnn_model.save(DOLLAR_BILL_MODEL_PATH)

    dollar_bill_train_end_time = time.time()
    dollar_bill_cnn_training_time = dollar_bill_train_end_time - dollar_bill_train_start_time
    dollar_bill_cnn_training_formatted_time = str(timedelta(seconds=int(dollar_bill_cnn_training_time)))
    print(f"Dollar bill model training completed in {dollar_bill_cnn_training_formatted_time} (hh:mm:ss).")


def load_trained_models():
    return (
        tf.keras.models.load_model(COIN_MODEL_PATH),         # Load the coin CNN model
        tf.keras.models.load_model(DOLLAR_BILL_MODEL_PATH)   # Load the dollar bill CNN model
    )

def preprocess_crop_image_for_model(crop_bgr_image, size):
    # Convert BGR image to RGB image
    crop_rgb_image = cv2.cvtColor(crop_bgr_image, cv2.COLOR_BGR2RGB)

    # Resize RGB image to model input size
    resized_rgb_image = cv2.resize(crop_rgb_image, size)

    # Convert to float32 and scale to [0, 1]
    normalized_rgb_image = resized_rgb_image.astype("float32") / 255.0

    # Add a batch dimension (1, image height, image width, 3)
    batch = np.expand_dims(normalized_rgb_image, axis=0)

    return batch

def detect_and_classify_objects_in_image(coin_model, dollar_bill_model, bgr_image):
    # Convert BGR image to grayscale image
    grayscale_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    # Apply Guassian blur to reduce noise
    guassian_blurred_image = cv2.GaussianBlur(grayscale_image, (5, 5), 0)

    # Apply threshold to the grayscale image to obtain a binary image
    _, binary_image = cv2.threshold(guassian_blurred_image, 0, 255, (cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU))

    # Find contours in the binary image
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []

    # Loop over and process each contour
    for contour in contours:
        # Compute a bounding box around the contour
        x, y, width, height = cv2.boundingRect(contour)

        # Filter out very small regions that are likely noise
        if width < 30 or height < 30:
            continue

        # Extract the region of interest from the original image
        crop_bgr_image = bgr_image[y:y + height, x:x + width]

        # Run prediction using both models
        coin_predictions = coin_model.predict(preprocess_crop_image_for_model(crop_bgr_image, (64, 64)), verbose=0)
        dollar_bill_predictions = dollar_bill_model.predict(preprocess_crop_image_for_model(crop_bgr_image, (128, 54)), verbose=0)

        # Get the highest confidence prediction from each model
        coin_prediction_max = np.max(coin_predictions)
        dollar_bill_prediction_max = np.max(dollar_bill_predictions)

        # Choose the predicted class from the model with the highest confidence prediction out of the two CNN models
        chosen_predicted_class = None
        confidence = None

        if coin_prediction_max >= dollar_bill_prediction_max:
            chosen_predicted_class = COIN_CLASS_NAMES[np.argmax(coin_predictions)]
            confidence = coin_prediction_max
        else:
            chosen_predicted_class = DOLLAR_BILL_CLASS_NAMES[np.argmax(dollar_bill_predictions)]
            confidence = dollar_bill_prediction_max
        
        # Skip detection if confidence is too low
        if confidence < 0.5:
            continue

        # Save the detection
        detections.append(
            {
                "bounding_box": (x, y, width, height),
                "class_name": chosen_predicted_class,
                "value": CLASS_VALUES[chosen_predicted_class],
                "confidence": float(confidence)
            }
        )

    return detections

def draw_detections_on_image(bgr_image, detections):
    # Copy the image so we do not modify the original
    image_with_bounding_boxes = bgr_image.copy()

    # Loop through the detections
    for detection in detections:
        x, y, width, height = detection["bounding_box"]
        detection_label = f"{detection['class_name']} (${detection['value']:.2f})"

        # Draw green rectangle around detected object (BGR format: (0, 255, 0))
        cv2.rectangle(image_with_bounding_boxes, (x, y), (x + width, y + height), (0, 255, 0), 2)

        # Compute text size for background box
        font_scale = 0.5
        font_thickness = 2
        text_size, _ = cv2.getTextSize(detection_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        text_width, text_height = text_size

        # Position text inside the bounding box
        text_x = x + 5
        text_y = y + text_height + 5

        # Ensure the text stays inside vertically
        if text_y > y + height:
            text_y = y + height - 5

        # Draw filled green rectangle as background for the detection label text
        cv2.rectangle(
            image_with_bounding_boxes,
            (text_x - 2, text_y - text_height - 4), # Top-left of background
            (text_x + text_width + 2, text_y + 2), # Bottom-right of background
            (0, 255, 0), # Green background
            -1 # Filled rectangle
        )

        # Draw black text on top of the green background inside the green bounding box of the detected object
        cv2.putText(
            image_with_bounding_boxes,
            detection_label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),  # Black text
            font_thickness
        )

    return image_with_bounding_boxes

class USCurrencyApp:
    def __init__(self, coin_model, dollar_bill_model):
        # Store pre-trained CNN models
        self.coin_model = coin_model
        self.dollar_bill_model = dollar_bill_model
        

        ################## Main Window ########################
        # Initialize the main window
        self.root = tk.Tk()
        self.root.title("US Currency Detector")
        # Set the window gemetry (Size) and Make it resizable
        self.root.geometry("800x700")
        self.root.resizable(True, True)


        ################### Top Panel ##########################
        # Create a top frame for the buttons
        self.top_frame = tk.Frame(self.root)
        self.top_frame.pack(side=tk.TOP, fill=tk.X)
        self.top_frame.pack_propagate(0)
        self.top_frame.config(height=30)

        # Create subframe for filename selection options
        self.filename_options_frame = tk.Frame(self.top_frame)
        self.filename_options_frame.pack(side=tk.TOP, fill=tk.X)

        self.filename_options_frame.grid_columnconfigure(0, weight=1)  # Left spacer column
        self.filename_options_frame.grid_columnconfigure(5, weight=1)  # Right spacer column
        
        # Create filename selection elements centered in the filename frame
        self.filename_entry_label = tk.Label(self.filename_options_frame, text="Filename: ")
        self.filename_entry_label.grid(row=0, column=1)
        self.filename_entry = tk.Entry(self.filename_options_frame)
        self.filename_entry.grid(row=0, column=2)
        self.browse_button = tk.Button(self.filename_options_frame, text="Select Image", command=self.browse_image)
        self.browse_button.grid(row=0, column=3)
        self.load_button = tk.Button(self.filename_options_frame, text="Load", command=self.load_file)
        self.load_button.grid(row=0, column=4)


        ################### Middle Panel ##########################
        # Create a top frame for displaying the image
        self.middle_frame = tk.Frame(self.root)
        self.middle_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        # Use a Canvas widget to display the image
        self.canvas = tk.Canvas(self.middle_frame, bg="gray")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        
        #################### Bottom Panel #######################
        # Create a bottom frame for displaying detection and classification results
        self.bottom_frame = tk.Frame(self.root)
        self.bottom_frame.pack(side=tk.BOTTOM, fill=tk.X)

        # Create scrollable text widget to display counts and total value
        self.results_text = tk.Text(self.bottom_frame, height=10, width=80)
        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Add a vertical scrollbar to the text widget
        scrollbar = tk.Scrollbar(self.bottom_frame, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.configure(yscrollcommand=scrollbar.set)

        # Make scrollable text widget uneditable by user
        self.results_text.config(state=tk.DISABLED)

    def browse_image(self):
        self.file_path = tk.filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg")]
        )
        if (self.file_path):
            self.filename_entry.delete(0, tk.END)
            self.filename_entry.insert(0, self.file_path)

    def load_file(self):
        filename = self.filename_entry.get()

        # Open selected image file for processing
        if (filename):
            # Load the image using opencv
            bgr_image = cv2.imread(filename)

            # If image failed to load, show an error message
            if bgr_image is None:
                self.results_text.config(state=tk.NORMAL)
                self.results_text.delete(1.0, tk.END)
                self.results_text.insert(tk.END, "Unable to open: Image could not be opened")
                self.results_text.config(state=tk.DISABLED)
                return

            # Run detection and classification on the image
            detections = detect_and_classify_objects_in_image(self.coin_model, self.dollar_bill_model, bgr_image)

            # Draw bounding boxes on the image
            image_with_bounding_boxes = draw_detections_on_image(bgr_image.copy(), detections)

            # Convert the image from BGR to RGB for display
            rgb_image = cv2.cvtColor(image_with_bounding_boxes, cv2.COLOR_BGR2RGB)

            # Save image with bounding boxes to disk before it is displayed on canvas
            base_name, file_extension = os.path.splitext(filename)
            output_path = f"{base_name} - Detected{file_extension}"

            bgr_image_to_save = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, bgr_image_to_save)

            # Resize image to fit inside canvas without changing canvas size and
            # convert the image to a Tkinter-compatible image object
            pillow_image = Image.fromarray(rgb_image)
            pillow_image.thumbnail((self.canvas.winfo_width(), self.canvas.winfo_height()))
            self.output_image = ImageTk.PhotoImage(pillow_image)

            # Clear any previous image on the canvas
            self.canvas.delete("all")

            # Draw the new image on the canvas
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.output_image)

            # Compute class counts and total value of detections
            detected_class_counts = {}
            total_detected_value = 0
            
            for detection in detections:
                detected_class_counts[detection["class_name"]] = detected_class_counts.get(detection["class_name"], 0) + 1
                total_detected_value += detection["value"]

            # Clear previous text and print new results
            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)

            self.results_text.insert(tk.END, "Detected denominations:\n")
            for class_name, count in detected_class_counts.items():
                if count > 0:
                    self.results_text.insert(
                        tk.END,
                        f"-> {class_name}: {count} ({CLASS_VALUES[class_name]:.2f} * {count} = {round((float(CLASS_VALUES[class_name]) * float(count)), 2)})\n"
                    )

            self.results_text.insert(tk.END, f"\nTotal value: ${total_detected_value:.2f}\n")
            
            self.results_text.config(state=tk.DISABLED)

        else:
            # Show message saying that file was not selected
            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, "Image not selected: Please select an image file")
            self.results_text.config(state=tk.DISABLED)

def main():
    # Train models if not already saved
    if not (os.path.exists(COIN_MODEL_PATH) and os.path.exists(DOLLAR_BILL_MODEL_PATH)):
        train_and_save_models()

    # Load pre-trained models
    coin_model, dollar_bill_model = load_trained_models()

    # Initialize and run the GUI app
    us_currency_app = USCurrencyApp(coin_model, dollar_bill_model)
    us_currency_app.root.mainloop()

# call main function to begin executing code from main function
if __name__ == "__main__":
    main()
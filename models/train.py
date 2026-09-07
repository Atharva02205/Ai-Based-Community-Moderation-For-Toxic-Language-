# ============================================================
# AI TOXIC LANGUAGE DETECTION USING MuRIL
# VS CODE / WINDOWS VERSION
# ============================================================

import os
import random
import numpy as np
import pandas as pd
import torch
import tkinter as tk
from tkinter import filedialog

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from datasets import Dataset, DatasetDict

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)


# ============================================================
# CELL 1 — LIBRARIES AND DEVICE
# ============================================================

print("=" * 60)
print("AI TOXIC LANGUAGE DETECTION")
print("=" * 60)

print("\nLibraries imported successfully!")

print("PyTorch:", torch.__version__)
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)

# Detect GPU automatically
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

if torch.cuda.is_available():

    print("GPU available: YES")
    print("GPU:", torch.cuda.get_device_name(0))

else:

    print("GPU available: NO")
    print("Training will run on CPU.")

    print(
        "\nNOTE: If you expected NVIDIA GPU acceleration, "
        "make sure your PyTorch installation supports CUDA."
    )


# ============================================================
# CELL 2 — SET RANDOM SEED
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("\nRandom seed:", SEED)


# ============================================================
# CELL 3 — SELECT CSV DATASET
# ============================================================

print("\n" + "=" * 60)
print("SELECT DATASET")
print("=" * 60)

print("\nA file selection window will open.")
print("Please select your CSV dataset.")

# Create hidden Tkinter window
root = tk.Tk()
root.withdraw()

# Open file picker
filename = filedialog.askopenfilename(
    title="Select Toxic Language CSV Dataset",
    filetypes=[
        ("CSV files", "*.csv"),
        ("All files", "*.*")
    ]
)

# Close Tkinter
root.destroy()

# Check whether user selected a file
if not filename:

    raise FileNotFoundError(
        "\nNo CSV file was selected.\n"
        "Please run the program again and select your dataset."
    )

print("\nSelected file:")
print(filename)


# ============================================================
# CELL 4 — LOAD CSV
# ============================================================

print("\nLoading dataset...")

# Check file exists
if not os.path.exists(filename):

    raise FileNotFoundError(
        f"\nDataset file not found:\n{filename}"
    )

# Check file size
file_size = os.path.getsize(filename)

if file_size == 0:

    raise ValueError(
        "\nThe selected CSV file is empty.\n"
        "Please select a valid dataset."
    )

try:

    df = pd.read_csv(filename)

except pd.errors.EmptyDataError:

    raise ValueError(
        "\nThe selected CSV file contains no data.\n"
        "Please select a valid CSV dataset."
    )

except Exception as e:

    raise ValueError(
        f"\nCould not read the CSV file.\n"
        f"Error: {e}"
    )


print("\nDataset loaded successfully!")

print("\nOriginal columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ============================================================
# CELL 5 — CLEAN COLUMN NAMES
# ============================================================

# Remove spaces from column names
df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)

print("\nCleaned columns:")
print(df.columns.tolist())


# ============================================================
# CELL 6 — AUTOMATICALLY FIND TEXT COLUMN
# ============================================================

possible_text_columns = [
    "text",
    "comment",
    "Example",
    "example",
    "sentence",
    "Text",
    "Comment"
]

TEXT_COLUMN = None

for column in possible_text_columns:

    if column in df.columns:

        TEXT_COLUMN = column
        break


# ============================================================
# CELL 7 — AUTOMATICALLY FIND LABEL COLUMN
# ============================================================

possible_label_columns = [
    "label",
    "Label",
    "toxic",
    "Toxic",
    "class",
    "Class"
]

LABEL_COLUMN = None

for column in possible_label_columns:

    if column in df.columns:

        LABEL_COLUMN = column
        break


# ============================================================
# CHECK COLUMNS
# ============================================================

if TEXT_COLUMN is None:

    raise ValueError(
        "\nCould not find the TEXT column.\n"
        f"Available columns: {list(df.columns)}\n\n"
        "Expected one of:\n"
        f"{possible_text_columns}"
    )


if LABEL_COLUMN is None:

    raise ValueError(
        "\nCould not find the LABEL column.\n"
        f"Available columns: {list(df.columns)}\n\n"
        "Expected one of:\n"
        f"{possible_label_columns}"
    )


print("\nDetected text column:", TEXT_COLUMN)
print("Detected label column:", LABEL_COLUMN)


# ============================================================
# CELL 8 — KEEP ONLY TEXT AND LABEL
# ============================================================

df = df[
    [TEXT_COLUMN, LABEL_COLUMN]
].copy()

# Standard column names
df.rename(
    columns={
        TEXT_COLUMN: "text",
        LABEL_COLUMN: "label"
    },
    inplace=True
)


# ============================================================
# CELL 9 — REMOVE MISSING VALUES
# ============================================================

before_cleaning = len(df)

df.dropna(
    subset=["text", "label"],
    inplace=True
)

print(
    f"\nRemoved {before_cleaning - len(df)} "
    "rows containing missing values."
)


# ============================================================
# CELL 10 — CLEAN TEXT
# ============================================================

df["text"] = (
    df["text"]
    .astype(str)
    .str.strip()
)


# Remove empty text rows
df = df[
    df["text"] != ""
].copy()


# ============================================================
# CELL 11 — CONVERT LABELS
# ============================================================

print("\nOriginal label values:")

print(
    df["label"]
    .value_counts()
)


# If labels are text
if df["label"].dtype == "object":

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "toxic": 1,
            "non-toxic": 0,
            "non toxic": 0,
            "nontoxic": 0,
            "1": 1,
            "0": 0
        })
    )


# Convert labels to numeric
df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
)


# Remove invalid labels
df.dropna(
    subset=["label"],
    inplace=True
)


# Convert to integer
df["label"] = df["label"].astype(int)


# ============================================================
# CELL 12 — KEEP ONLY BINARY LABELS
# ============================================================

df = df[
    df["label"].isin([0, 1])
].copy()


# ============================================================
# CELL 13 — REMOVE DUPLICATES
# ============================================================

before_duplicates = len(df)

df.drop_duplicates(
    subset=["text"],
    inplace=True
)

print(
    f"Removed {before_duplicates - len(df)} "
    "duplicate texts."
)


# Reset index
df.reset_index(
    drop=True,
    inplace=True
)


# ============================================================
# CHECK DATASET
# ============================================================

if len(df) == 0:

    raise ValueError(
        "\nDataset contains no valid rows after cleaning."
    )


if df["label"].nunique() < 2:

    raise ValueError(
        "\nDataset must contain both classes:\n"
        "0 = Non-Toxic\n"
        "1 = Toxic"
    )


# ============================================================
# CELL 14 — DATASET INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("Total samples:", len(df))

print("\nColumns:")
print(df.columns.tolist())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nSample data:")
print(df.head(10))


# ============================================================
# CELL 15 — TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)


# Reset indices
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)


print("\n" + "=" * 60)
print("DATASET SPLIT")
print("=" * 60)

print("Total:", len(df))
print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


# ============================================================
# CELL 16 — CONVERT TO HUGGING FACE DATASET
# ============================================================

dataset = DatasetDict({

    "train": Dataset.from_pandas(
        train_df[["text", "label"]],
        preserve_index=False
    ),

    "validation": Dataset.from_pandas(
        val_df[["text", "label"]],
        preserve_index=False
    ),

    "test": Dataset.from_pandas(
        test_df[["text", "label"]],
        preserve_index=False
    )
})


print("\nHugging Face Dataset:")
print(dataset)


# ============================================================
# CELL 17 — LOAD MuRIL TOKENIZER
# ============================================================

MODEL_NAME = "google/muril-base-cased"

MAX_LENGTH = 128

print("\n" + "=" * 60)
print("LOADING MuRIL TOKENIZER")
print("=" * 60)

print("Model:", MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("MuRIL tokenizer loaded successfully!")


# ============================================================
# CELL 18 — TOKENIZATION
# ============================================================

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH
    )


print("\nTokenizing dataset...")

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenization completed!")

print("\nExample tokenized data:")

print(
    tokenized_dataset["train"][0]
)


# ============================================================
# CELL 19 — LOAD MuRIL MODEL
# ============================================================

print("\n" + "=" * 60)
print("LOADING MuRIL MODEL")
print("=" * 60)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

print("MuRIL classification model loaded!")


# ============================================================
# CELL 20 — DATA COLLATOR
# ============================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

print("Data collator ready!")


# ============================================================
# CELL 21 — EVALUATION FUNCTION
# ============================================================

def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    predictions = np.argmax(
        predictions,
        axis=1
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            zero_division=0
        )
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# ============================================================
# CELL 22 — TRAINING SETTINGS
# ============================================================

# Create output directory
OUTPUT_DIR = os.path.join(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    ),
    "models",
    "muril-toxic-model"
)

FINAL_MODEL_PATH = os.path.join(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    ),
    "models",
    "muril-toxic-final"
)


print("\n" + "=" * 60)
print("TRAINING CONFIGURATION")
print("=" * 60)

print("Output directory:", OUTPUT_DIR)
print("Final model path:", FINAL_MODEL_PATH)
print("Batch size: 8")
print("Epochs: 3")
print("Learning rate: 2e-5")
print("Maximum sequence length:", MAX_LENGTH)


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    eval_strategy="epoch",

    save_strategy="epoch",

    learning_rate=2e-5,

    per_device_train_batch_size=8,

    per_device_eval_batch_size=8,

    num_train_epochs=3,

    weight_decay=0.01,

    logging_steps=10,

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    greater_is_better=True,

    report_to="none",

    fp16=torch.cuda.is_available(),

    # Helps prevent unnecessary CPU thread usage
    dataloader_num_workers=0
)


# ============================================================
# CELL 23 — CREATE TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=tokenized_dataset["train"],

    eval_dataset=tokenized_dataset["validation"],

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics
)


print("\nTrainer created successfully!")


# ============================================================
# CELL 24 — TRAIN MODEL
# ============================================================

print("\n" + "=" * 60)
print("STARTING MuRIL TRAINING")
print("=" * 60)

print("\nTraining started...")

trainer.train()

print("\nTraining completed!")


# ============================================================
# CELL 25 — TEST MODEL
# ============================================================

print("\n" + "=" * 60)
print("TEST SET EVALUATION")
print("=" * 60)

test_results = trainer.evaluate(
    tokenized_dataset["test"]
)

print("\nTest results:")

for key, value in test_results.items():

    if isinstance(value, float):

        print(
            f"{key}: {value:.4f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


# ============================================================
# CELL 26 — CLASSIFICATION REPORT
# ============================================================

predictions = trainer.predict(
    tokenized_dataset["test"]
)

predicted_labels = np.argmax(
    predictions.predictions,
    axis=1
)

true_labels = np.array(
    test_df["label"]
)


print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=[
            "Non-Toxic",
            "Toxic"
        ],
        zero_division=0
    )
)


# ============================================================
# CELL 27 — CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    true_labels,
    predicted_labels
)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)


# ============================================================
# CELL 28 — SAVE MODEL
# ============================================================

print("\n" + "=" * 60)
print("SAVING MODEL")
print("=" * 60)

os.makedirs(
    FINAL_MODEL_PATH,
    exist_ok=True
)

trainer.save_model(
    FINAL_MODEL_PATH
)

tokenizer.save_pretrained(
    FINAL_MODEL_PATH
)

print("\nModel saved successfully!")

print("Model location:")
print(FINAL_MODEL_PATH)


# ============================================================
# CELL 29 — PREDICTION FUNCTION
# ============================================================

def predict_toxicity(text):

    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    # Get model device
    device = model.device

    # Move tensors to model device
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Disable gradient calculation
    with torch.no_grad():

        outputs = model(
            **inputs
        )

    # Convert logits to probabilities
    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    # Get predicted class
    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    # Get confidence
    confidence = probabilities[
        0,
        predicted_class
    ].item()

    # Convert class to label
    if predicted_class == 1:

        result = "TOXIC"

    else:

        result = "NON-TOXIC"

    return result, confidence


# ============================================================
# CELL 30 — TEST EXAMPLES
# ============================================================

test_sentences = [

    "तुम बहुत अच्छे हो",

    "तू बहुत बेवकूफ है",

    "Tum bahut acche ho",

    "Tu pagal hai kya",

    "You are a wonderful person",

    "You are an idiot"

]


print("\n" + "=" * 60)
print("TEST PREDICTIONS")
print("=" * 60)


for sentence in test_sentences:

    result, confidence = predict_toxicity(
        sentence
    )

    print("\nText:", sentence)

    print("Prediction:", result)

    print(
        "Confidence:",
        round(
            confidence * 100,
            2
        ),
        "%"
    )


# ============================================================
# CELL 31 — ENTER YOUR OWN TEXT
# ============================================================

print("\n" + "=" * 60)
print("INTERACTIVE TOXICITY PREDICTION")
print("=" * 60)

print(
    "\nEnter a sentence/comment to classify."
)

print(
    "Type 'exit' to stop."
)


while True:

    user_text = input(
        "\nEnter your Sentence/Comment: "
    )

    if user_text.lower().strip() == "exit":

        print("\nPrediction stopped.")

        break


    # Don't process empty input
    if not user_text.strip():

        print(
            "Please enter a valid sentence."
        )

        continue


    result, confidence = predict_toxicity(
        user_text
    )


    print("\nPrediction:", result)

    print(
        "Confidence:",
        round(
            confidence * 100,
            2
        ),
        "%"
    )


# ============================================================
# END
# ============================================================

print("\n" + "=" * 60)
print("PROGRAM FINISHED")
print("=" * 60)
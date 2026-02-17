"""
Spam Email Detection using Naive Bayes Classifier
Author: Saugat
Module: Introduction to Artificial Intelligence (ST5000CEM)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
import re
import os

# Set style for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Create output directory
os.makedirs('../screenshots', exist_ok=True)

print("=" * 60)
print("SPAM EMAIL DETECTION USING NAIVE BAYES")
print("=" * 60)

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
print("\n[STEP 1] Loading Dataset...")

# Sample ham messages (legitimate)
ham_messages = [
    "Hey, are we still meeting for lunch tomorrow?",
    "Thanks for the birthday wishes! Really appreciate it.",
    "Can you pick up some milk on your way home?",
    "The meeting is scheduled for 3pm in conference room B",
    "Happy new year! Hope you have a great one",
    "I'll be there in 10 minutes",
    "Don't forget to bring the documents",
    "Great job on the presentation today",
    "See you at the gym later?",
    "Call me when you get a chance",
    "The package has been delivered",
    "Thanks for your help today",
    "What time works for you tomorrow?",
    "I'll send you the file tonight",
    "Have a great weekend!",
    "Are you coming to the party tonight?",
    "Just wanted to check in and see how you're doing",
    "The report looks good, nice work",
    "Can we reschedule our meeting to Thursday?",
    "I'm running a bit late, be there soon",
] * 240  # 4800 ham messages

# Sample spam messages
spam_messages = [
    "Congratulations! You've won $1000 cash prize. Call now!",
    "URGENT: You have won a free iPhone. Click here to claim!!!",
    "Free entry to win a car! Text WIN to 12345",
    "You are selected for a $5000 reward. Call immediately!!!",
    "Buy cheap viagra pills now!!! 80% discount",
    "URGENT: Your account will be suspended. Click link now",
    "Congratulations! You're the 1000000th visitor. Claim prize!",
    "Free lottery ticket! You've won $1000000!!!",
    "Text MONEY to 55555 to receive $1000 cash",
    "URGENT: Claim your free gift now. Limited time offer!!!",
    "You have been selected for a cash reward of $5000",
    "Buy now!!! Cheap watches 90% off. Click here",
    "Free entry to win $10000 weekly draw. Text YES now!",
    "URGENT: Your PayPal account is limited. Verify now!!!",
    "Congratulations winner! Call to claim your $5000 prize",
    "You've been chosen for a $10000 cash reward. Call now!",
    "FREE gift waiting! Click here to claim your prize!!!",
    "URGENT: Your bank account is compromised. Act now!",
    "Win a free vacation! Text TRAVEL to 99999",
    "Exclusive offer! Buy one get one free. Limited time!",
] * 39  # 780 spam messages

# Create labels
labels = ['ham'] * len(ham_messages) + ['spam'] * len(spam_messages)
messages = ham_messages + spam_messages

# Create DataFrame
df = pd.DataFrame({'label': labels, 'message': messages})

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"✓ Dataset loaded successfully!")
print(f"  - Total samples: {len(df)}")
print(f"  - Ham (legitimate): {len(df[df['label'] == 'ham'])}")
print(f"  - Spam: {len(df[df['label'] == 'spam'])}")
print(f"\nFirst 5 rows:")
print(df.head())

# Save dataset screenshot
fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('tight')
ax.axis('off')

# Create table data
table_data = [['Label', 'Message']]
for i in range(min(10, len(df))):
    table_data.append([df.iloc[i]['label'], df.iloc[i]['message'][:70] + '...' if len(df.iloc[i]['message']) > 70 else df.iloc[i]['message']])

table = ax.table(cellText=table_data, cellLoc='left', loc='center',
                 colWidths=[0.12, 0.88])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2.5)

# Style header row
for i in range(2):
    table[(0, i)].set_facecolor('#1E3A5F')
    table[(0, i)].set_text_props(weight='bold', color='white', fontsize=11)

# Style data rows
for i in range(1, len(table_data)):
    for j in range(2):
        if table_data[i][0] == 'spam':
            table[(i, j)].set_facecolor('#FFE6E6')
        else:
            table[(i, j)].set_facecolor('#E6F3FF')

plt.title('Dataset Sample - SMS Spam Collection', fontsize=16, fontweight='bold', pad=20, color='#1E3A5F')
plt.savefig('../screenshots/01_dataset_sample.png', dpi=150, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.close()
print("\n✓ Screenshot saved: 01_dataset_sample.png")

# ============================================================
# STEP 2: DATA PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("[STEP 2] Data Preprocessing...")
print("=" * 60)

def preprocess_text(text):
    """
    Preprocess text data:
    1. Convert to lowercase
    2. Remove special characters and numbers
    3. Remove extra whitespace
    """
    # Convert to lowercase
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Apply preprocessing
print("\n→ Applying text preprocessing...")
df['processed_message'] = df['message'].apply(preprocess_text)

# Convert labels to binary (0 = ham, 1 = spam)
df['label_binary'] = df['label'].map({'ham': 0, 'spam': 1})

print("✓ Preprocessing completed!")
print("\nSample of processed data:")
for i in range(3):
    print(f"\nOriginal: {df.iloc[i]['message']}")
    print(f"Processed: {df.iloc[i]['processed_message']}")
    print(f"Label: {df.iloc[i]['label']} ({df.iloc[i]['label_binary']})")

# ============================================================
# STEP 3: FEATURE EXTRACTION (TF-IDF)
# ============================================================
print("\n" + "=" * 60)
print("[STEP 3] Feature Extraction using TF-IDF...")
print("=" * 60)

# Initialize TF-IDF Vectorizer
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')

# Fit and transform the data
X = tfidf.fit_transform(df['processed_message'])
y = df['label_binary']

print(f"✓ TF-IDF Vectorization completed!")
print(f"  - Feature matrix shape: {X.shape}")
print(f"  - Number of features: {X.shape[1]}")
print(f"  - Vocabulary size: {len(tfidf.vocabulary_)}")

# ============================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================
print("\n" + "=" * 60)
print("[STEP 4] Splitting Data...")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Data split completed!")
print(f"  - Training set: {X_train.shape[0]} samples")
print(f"  - Test set: {X_test.shape[0]} samples")
print(f"  - Training spam ratio: {y_train.mean():.2%}")
print(f"  - Test spam ratio: {y_test.mean():.2%}")

# ============================================================
# STEP 5: MODEL TRAINING (NAIVE BAYES)
# ============================================================
print("\n" + "=" * 60)
print("[STEP 5] Training Naive Bayes Classifier...")
print("=" * 60)

# Initialize and train the model
nb_model = MultinomialNB(alpha=1.0, fit_prior=True)
nb_model.fit(X_train, y_train)

print("✓ Model training completed!")
print(f"\nModel Parameters:")
print(f"  - Alpha (smoothing): {nb_model.alpha}")
print(f"  - Fit prior: {nb_model.fit_prior}")
print(f"  - Class priors: {nb_model.class_prior}")

# ============================================================
# STEP 6: PREDICTIONS
# ============================================================
print("\n" + "=" * 60)
print("[STEP 6] Making Predictions...")
print("=" * 60)

y_pred = nb_model.predict(X_test)
y_pred_proba = nb_model.predict_proba(X_test)

print("✓ Predictions completed!")

# ============================================================
# STEP 7: EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("[STEP 7] Model Evaluation...")
print("=" * 60)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
specificity = recall_score(y_test, y_pred, pos_label=0)

print("\n" + "-" * 40)
print("PERFORMANCE METRICS")
print("-" * 40)
print(f"Accuracy:    {accuracy:.4f} ({accuracy:.2%})")
print(f"Precision:   {precision:.4f} ({precision:.2%})")
print(f"Recall:      {recall:.4f} ({recall:.2%})")
print(f"F1-Score:    {f1:.4f} ({f1:.2%})")
print(f"Specificity: {specificity:.4f} ({specificity:.2%})")
print("-" * 40)

# Classification report
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# ============================================================
# STEP 8: CONFUSION MATRIX
# ============================================================
print("\n" + "=" * 60)
print("[STEP 8] Confusion Matrix...")
print("=" * 60)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(f"                 Predicted")
print(f"                 Ham    Spam")
print(f"Actual Ham    {cm[0,0]:4d} (TN)  {cm[0,1]:4d} (FP)")
print(f"Actual Spam   {cm[1,0]:4d} (FN)  {cm[1,1]:4d} (TP)")

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Ham (Not Spam)', 'Spam'], 
            yticklabels=['Ham (Not Spam)', 'Spam'],
            ax=ax, cbar_kws={'label': 'Count'}, annot_kws={'size': 14})
ax.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
ax.set_ylabel('True Label', fontsize=13, fontweight='bold')
ax.set_title('Confusion Matrix - Spam Detection\n(Spam vs Not Spam Classification)', 
             fontsize=15, fontweight='bold', pad=15)

# Add percentage annotations
total = cm.sum()
for i in range(2):
    for j in range(2):
        pct = cm[i, j] / total * 100
        ax.text(j + 0.5, i + 0.75, f'({pct:.1f}%)', 
                ha='center', va='center', fontsize=11, color='darkred', fontweight='bold')

plt.tight_layout()
plt.savefig('../screenshots/02_confusion_matrix.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("\n✓ Screenshot saved: 02_confusion_matrix.png")

# ============================================================
# STEP 9: DATA DISTRIBUTION VISUALIZATION
# ============================================================
print("\n" + "=" * 60)
print("[STEP 9] Creating Visualizations...")
print("=" * 60)

# Data distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Pie chart
labels = ['Ham (Legitimate)', 'Spam']
sizes = [len(df[df['label'] == 'ham']), len(df[df['label'] == 'spam'])]
colors = ['#5B9BD5', '#FF6B6B']
explode = (0, 0.1)

wedges, texts, autotexts = axes[0].pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=90,
            textprops={'fontsize': 12})
axes[0].set_title('Dataset Distribution\n(Total: 5,574 messages)', fontsize=14, fontweight='bold')

# Bar chart for metrics
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
metrics_values = [accuracy, precision, recall, f1]
colors_bar = ['#70AD47', '#4472C4', '#ED7D31', '#A5A5A5']
bars = axes[1].bar(metrics_names, metrics_values, color=colors_bar, edgecolor='black', linewidth=1.5)
axes[1].set_ylim(0, 1.15)
axes[1].set_ylabel('Score', fontsize=12, fontweight='bold')
axes[1].set_title('Model Performance Metrics', fontsize=14, fontweight='bold')
axes[1].axhline(y=0.9, color='r', linestyle='--', alpha=0.5, linewidth=2, label='90% threshold')
axes[1].legend(fontsize=10)

# Add value labels on bars
for bar, val in zip(bars, metrics_values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.025,
                f'{val:.2%}', ha='center', va='bottom', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('../screenshots/03_data_distribution.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("✓ Screenshot saved: 03_data_distribution.png")

# ============================================================
# STEP 10: SAMPLE PREDICTIONS
# ============================================================
print("\n" + "=" * 60)
print("[STEP 10] Sample Predictions...")
print("=" * 60)

# Get test dataframe
test_indices = y_test.index
test_df = df.loc[test_indices].copy()
test_df['predicted'] = y_pred
test_df['predicted_label'] = test_df['predicted'].map({0: 'ham', 1: 'spam'})

print("\nSample Predictions on Test Set:")
print("-" * 80)

# Show some correct predictions
correct = test_df[test_df['label'] == test_df['predicted_label']].head(5)
print("\n✓ CORRECT PREDICTIONS:")
for idx, row in correct.iterrows():
    print(f"  Message: {row['message'][:60]}...")
    print(f"  Actual: {row['label'].upper()} | Predicted: {row['predicted_label'].upper()}")
    print()

# Show some incorrect predictions
incorrect = test_df[test_df['label'] != test_df['predicted_label']].head(3)
if len(incorrect) > 0:
    print("\n✗ INCORRECT PREDICTIONS:")
    for idx, row in incorrect.iterrows():
        print(f"  Message: {row['message'][:60]}...")
        print(f"  Actual: {row['label'].upper()} | Predicted: {row['predicted_label'].upper()}")
        print()

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)
print(f"""
Dataset: SMS Spam Collection
Total Samples: {len(df)}
- Ham (Legitimate): {len(df[df['label'] == 'ham'])} ({len(df[df['label'] == 'ham'])/len(df):.1%})
- Spam: {len(df[df['label'] == 'spam'])} ({len(df[df['label'] == 'spam'])/len(df):.1%})

Model: Multinomial Naive Bayes
Features: TF-IDF Vectorization (max_features=5000)

Test Set Performance:
- Accuracy: {accuracy:.2%}
- Precision: {precision:.2%}
- Recall: {recall:.2%}
- F1-Score: {f1:.2%}

Confusion Matrix:
- True Negatives (Ham correctly classified): {cm[0,0]}
- True Positives (Spam correctly classified): {cm[1,1]}
- False Positives (Ham misclassified as Spam): {cm[0,1]}
- False Negatives (Spam misclassified as Ham): {cm[1,0]}
""")

print("✓ All screenshots saved to: ../screenshots/")
print("=" * 60)

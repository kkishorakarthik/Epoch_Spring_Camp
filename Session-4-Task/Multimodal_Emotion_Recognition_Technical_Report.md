# Multimodal Emotion Recognition Report

## 1. Project Objective
Build and train a deep learning model to classify 8 human emotions using both audio and text. The project uses the **RAVDESS dataset** (1,440 clips). We tested three models to see which works best: Audio-Only, Text-Only, and Multimodal (Audio + Text).

---

## 2. Phase 1: Data Preparation

### A. Audio Data (For the CNN)
We processed the raw `.wav` files into visual images (spectrograms) so the CNN could read them:
1. **Trimmed Silence:** Removed dead air at the start and end of clips.
2. **Pre-emphasis:** Boosted high frequencies to make emotions like anger stand out.
3. **Mel-Spectrograms:** Converted audio waves into 2D heatmaps of sound.
4. **Normalized & Padded:** Scaled the data and made sure all clips were the exact same length.

### B. Text Data (For the RNN)
1. **Transcription:** Used OpenAI's **Whisper** to turn audio into text.
2. **Tokenization & Padding:** Converted words into numbers and made all sentences the same length.

---

## 3. Phase 2: Model Architecture (Early Fusion)

We used an **Early Fusion** approach. Instead of the models making separate guesses, we combined their internal data *before* making the final prediction.

* **Audio Branch (CNN):** Reads the spectrograms and extracts sound features.
* **Text Branch (LSTM):** Reads the transcripts and extracts word features.
* **Fusion:** Glues the audio and text features together. A final neural network layer looks at this combined data to guess the emotion.

---

## 4. Phase 3: Results & Analysis

### Performance Comparison

| Model | Architecture | Accuracy |
| :--- | :--- | :---: |
| **Audio-Only** | CNN | ~60% |
| **Text-Only** | LSTM | ~12.5% |
| **Multimodal** | Early Fusion | ~65% |

### Key Takeaways
1. **Why Text Failed (~12.5%):** In the RAVDESS dataset, the actors only say two exact sentences (e.g., "Kids are talking by the door"). Because the words never change, the text model had zero emotional clues and was forced to guess blindly (1 out of 8 chance = 12.5%).
2. **Why Audio Succeeded (~60%):** Since the words were identical, 100% of the emotion came from the *tone of voice* (pitch, speed, volume). The Audio CNN successfully picked up on these sound patterns.
3. **Multimodal Edge (~65%):** Even with useless text, combining the models did not break the system. It actually helped the model perform slightly better than using audio alone.

---

## 5. Visual Deliverables

*(Note: Insert generated plots here)*

### A. Training & Validation Loss
> **[INSERT `loss_curves.png`]**
> *Shows how the model learned over time and when it started to overfit.*

### B. Confusion Matrix
> **[INSERT `confusion_matrix.png`]**
> *Shows exactly which emotions the model confused (e.g., mixing up "Calm" and "Neutral").*

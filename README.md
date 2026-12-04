<p align="center">
  <img src="docs/images/banner.png" alt="Hotel Booking Cancellation Prediction" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-1f3b57?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-2a9d8f?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/imbalanced--learn-SMOTE-e76f51" alt="imbalanced-learn">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-f4a261?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Google%20Colab-ready-1f3b57?logo=googlecolab&logoColor=white" alt="Colab">
</p>

Every cancelled booking is a room that could have been sold to someone else. This project uses machine learning to predict whether a hotel booking will be **cancelled** or **honoured**, so a hotel can overbook, chase deposits or follow up with the guest *before* the room goes empty.

We cleaned **119,193 real bookings**, explored what drives cancellations, balanced the classes with **SMOTE**, used a hand-written **genetic algorithm** to cut **166 features down to 94**, and compared three classifiers. The best model, a **neural network (MLP)**, gets **85.7% accuracy** and an **F1 score of 0.852**.

---

## Contents

- [The pipeline at a glance](#the-pipeline-at-a-glance)
- [What we did, step by step](#what-we-did-step-by-step)
  - [1. Cleaning the data](#1-cleaning-the-data)
  - [2. Exploring the data](#2-exploring-the-data)
  - [3. Balancing the classes with SMOTE](#3-balancing-the-classes-with-smote)
  - [4. Feature engineering](#4-feature-engineering)
  - [5. Feature selection with a genetic algorithm](#5-feature-selection-with-a-genetic-algorithm)
  - [6. Training the models](#6-training-the-models)
  - [7. Results](#7-results)
- [Key takeaways](#key-takeaways)
- [How to run it](#how-to-run-it)
- [Project structure](#project-structure)
- [Next steps](#next-steps)
- [Team](#team)

---

## The pipeline at a glance

<p align="center">
  <img src="docs/images/pipeline.gif" alt="Seven-stage pipeline: clean, explore, balance, engineer, select, model, evaluate" width="100%">
</p>

| Stage | What happens | Result |
|---|---|---|
| **Clean** | Fix nulls, drop duplicates and impossible rows, clip outliers, one-hot encode | 119,193 rows × 168 columns |
| **Explore** | 14 charts on seasonality, price, lead time, hotel, segment and customer type | Clear, non-random patterns |
| **Balance** | SMOTE oversamples the minority class | 1.7 : 1 → 1 : 1 (150,012 rows) |
| **Engineer** | New features for stay length, party size, price per person and families | 4 new features |
| **Select** | Genetic algorithm picks the feature subset that maximises F1 | 166 → 94 features (−43.4%) |
| **Model** | Decision Tree, K-Nearest Neighbours, Neural Network (MLP) | 80/20 stratified split |
| **Evaluate** | Accuracy, precision, recall, F1, confusion matrices, feature importance | MLP wins, F1 = 0.852 |

---

## What we did, step by step

### 1. Cleaning the data

The raw file, [`data/hotel_bookings.csv`](data/hotel_bookings.csv), is a version of the **Hotel Booking Demand** dataset: one row per booking with lead time, arrival dates, length of stay, party size, price (ADR), deposit type, market segment, customer type, country and city. The target column is `is_canceled` (1 = cancelled, 0 = guest showed up).

| Problem | Fix |
|---|---|
| Missing `children`, `country`, `agent`, `company` | Filled with `0` or `"Unknown"` |
| Months stored as text (`"July"`) | Mapped to numbers 1–12 |
| Duplicate bookings | Dropped |
| Bookings with 0 adults, 0 children and 0 babies | Dropped as impossible |
| Negative prices and extreme outliers | Removed negatives; clipped `adr`, `lead_time` and stay lengths at the 99th percentile |
| Countries with fewer than 30 bookings | Grouped into `"Other"` |
| Text categories (hotel, meal, segment, channel, room types, deposit, customer type, country, city) | One-hot encoded |
| `reservation_status` reveals the answer | **Dropped** to prevent data leakage, along with the `agent` and `company` IDs |

The cleaned dataset is saved as [`data/hotel_bookings_cleaned.csv`](data/hotel_bookings_cleaned.csv).

### 2. Exploring the data

**Cancellations are common, and the classes are imbalanced.** 37.1% of bookings are cancelled (44,187 cancelled vs 75,006 kept).

<p align="center"><img src="docs/images/class_imbalance.png" alt="Cancelled vs not cancelled bookings" width="55%"></p>

**Bookings follow real patterns.** Volume moves with the month and the week of the year and differs by city, so these columns carry signal and were kept for modelling.

<table>
  <tr>
    <td><img src="docs/images/bookings_by_month.png" alt="Bookings by month"></td>
    <td><img src="docs/images/bookings_by_week.png" alt="Bookings by week number"></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/images/bookings_by_city.png" alt="Bookings by city" width="70%"></td>
  </tr>
</table>

**Last-minute bookers almost always show up.** Most kept bookings are made a few days before arrival. Cancelled bookings tend to be made weeks or months ahead, which leaves plenty of time for plans to change.

<p align="center"><img src="docs/images/lead_time.png" alt="Lead time by cancellation status" width="75%"></p>

**Price matters a little, but it isn't the whole story.** Guests who cancel paid a slightly higher median daily rate, but the two groups overlap heavily.

<p align="center"><img src="docs/images/adr_vs_cancellation.png" alt="ADR vs cancellation status" width="60%"></p>

**City hotels are riskier than resorts.** City hotels cancel at roughly **41–43%**, compared with about **27–28%** for resort hotels.

<table>
  <tr>
    <td><img src="docs/images/bookings_by_hotel.png" alt="Bookings by hotel"></td>
    <td><img src="docs/images/cancel_rate_by_hotel.png" alt="Cancellation rate by hotel"></td>
  </tr>
</table>

**How a booking was made matters.** Most bookings come through online travel agents. **Group** bookings cancel most often (~61%), while direct, corporate and complimentary bookings are the most reliable.

<table>
  <tr>
    <td><img src="docs/images/bookings_by_segment.png" alt="Bookings by market segment"></td>
    <td><img src="docs/images/cancel_rate_by_segment.png" alt="Cancellation rate by market segment"></td>
  </tr>
</table>

**Who the customer is matters too.** Most bookings are from *transient* guests (individuals and small families), and they cancel the most (~40%). Group contracts rarely cancel (~10%).

<table>
  <tr>
    <td><img src="docs/images/bookings_by_customer.png" alt="Bookings by customer type"></td>
    <td><img src="docs/images/cancel_rate_by_customer.png" alt="Cancellation rate by customer type"></td>
  </tr>
</table>

**The correlation heatmap shows which features push each way.** Lead time, deposit type, previous cancellations and bookings from Portugal (`country_PRT`) push towards *cancelled*. Special requests and requested parking spaces push towards *shows up*.

<details>
<summary><b>Show the full correlation heatmap</b></summary>
<p align="center"><img src="docs/images/correlation_heatmap.png" alt="Correlation heatmap of all numerical features"></p>
</details>

### 3. Balancing the classes with SMOTE

With 1.7 kept bookings for every cancelled one, a model can look accurate just by leaning towards "not cancelled". **SMOTE** (Synthetic Minority Over-sampling Technique) creates new, realistic cancelled bookings by interpolating between real ones until both classes have **75,006 rows each**.

<p align="center"><img src="docs/images/smote.gif" alt="Animation: SMOTE grows the cancelled class from 44,187 to 75,006" width="60%"></p>

### 4. Feature engineering

We added four features that describe a booking in human terms:

| Feature | Formula | Why |
|---|---|---|
| `total_stay` | weekend nights + week nights | Longer trips are planned differently |
| `total_people` | adults + children + babies | Party size |
| `adr_per_person` | ADR ÷ total people | What each guest is really paying |
| `is_family` | 1 if children or babies > 0 | Families behave differently from solo travellers |

### 5. Feature selection with a genetic algorithm

After one-hot encoding there are **166 features**, and many of them are noise. Rather than picking by hand, we wrote a **genetic algorithm from scratch** to evolve the best subset:

- **Chromosome:** a 166-bit mask, where each bit says whether a feature is kept.
- **Fitness:** the 3-fold cross-validated **F1 score** of a Decision Tree trained on that subset, run on a 20,000-row sample for speed.
- **Evolution:** a population of 15 over 20 generations, using tournament selection (size 3), single-point crossover (rate 0.7) and bit-flip mutation (rate 0.1).

The best F1 jumped from 0.78 to **0.811** within the first few generations and then held steady. The winning mask keeps **94 features (a 43.4% reduction)**.

<p align="center"><img src="docs/images/ga_convergence.gif" alt="Animation: genetic algorithm fitness converging to F1 0.811 with 94 features" width="100%"></p>

### 6. Training the models

The balanced, GA-selected data (150,012 rows × 94 features) was split **80/20 with stratification**: 120,009 rows for training and 30,003 for testing.

| Model | Configuration |
|---|---|
| **Decision Tree** | `max_depth=18`, `min_samples_split=16`, `min_samples_leaf=18` |
| **K-Nearest Neighbours** | `n_neighbors=5` |
| **Neural Network (MLP)** | two hidden layers `(100, 50)`, `max_iter=300` |

### 7. Results

<p align="center"><img src="docs/images/results.gif" alt="Animation: accuracy, precision, recall and F1 for the three models" width="85%"></p>

| Model | Accuracy | Precision | Recall | **F1** | Train time | Predict time |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Decision Tree | 0.847 | 0.854 | **0.836** | 0.845 | 1.8 s | 0.02 s |
| K-Nearest Neighbours | 0.818 | 0.821 | 0.812 | 0.817 | 0.1 s | 41.4 s |
| **Neural Network (MLP)** 🏆 | **0.857** | **0.883** | 0.824 | **0.852** | 73.5 s | 0.2 s |

- **The MLP is the best all-rounder.** It has the highest accuracy and F1, and when it flags a cancellation it's right 88% of the time.
- **The Decision Tree is a close second.** It trains in under 2 seconds, catches the most cancellations (highest recall) and is fully explainable.
- **KNN trails.** It trains instantly but takes 41 seconds to predict, because it compares every test booking with all 120k training rows.

<p align="center"><img src="docs/images/metrics_comparison.png" alt="Accuracy, F1, precision vs recall and training time comparison" width="85%"></p>

**Confusion matrices.** Each model's correct and incorrect predictions on the 30,003 test bookings:

<p align="center"><img src="docs/images/confusion_matrices.png" alt="Confusion matrices for Decision Tree, KNN and MLP" width="100%"></p>

**What drives a cancellation?** According to the Decision Tree, the strongest signals are a **non-refundable deposit**, **lead time**, bookings from **Portugal**, the number of **special requests** and the **offline travel-agent** segment.

<p align="center"><img src="docs/images/feature_importance.png" alt="Top 10 most important features" width="80%"></p>

---

## Key takeaways

1. **Lead time is the biggest early warning.** The further ahead a booking is made, the more likely it is to be cancelled. Last-minute guests almost always arrive.
2. **Engaged guests show up.** Special requests and parking requests are strong signs that the guest is committed.
3. **Where a booking comes from matters.** Group bookings and online travel agents cancel far more than direct or corporate bookings.
4. **City hotels need tighter policies** than resorts, since their cancellation rate is about 1.5× higher.
5. **Deposit type is the single most important feature,** so deposit policy is the hotel's strongest lever.

---

## How to run it

The notebook was written in **Google Colab**. It runs locally too; only the file paths change.

### Option A: Google Colab (quickest)

1. Open [Google Colab](https://colab.research.google.com/) and upload [`notebook/main.ipynb`](notebook/main.ipynb).
2. Upload [`data/hotel_bookings.csv`](data/hotel_bookings.csv) to your Google Drive.
3. In the **Data Preprocessing** cell, point `data_path` to the file's location in your Drive:
   ```python
   data_path = r"/content/drive/MyDrive/<your-folder>/hotel_bookings.csv"
   ```
   Then set `clean_path` in the next cell to wherever you want the cleaned CSV saved.
4. Click **Runtime → Run all**. Approve the Google Drive prompt when it appears. The genetic algorithm takes about 2 minutes and the MLP about 1–2 minutes.

### Option B: Run locally (VS Code / Jupyter)

```bash
# 1. Clone the repo
git clone https://github.com/Antoni-Mikhaiel/hotelProject.git
cd hotelProject

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt jupyter

# 4. Launch the notebook
jupyter notebook notebook/main.ipynb
```

Then make two small edits for local paths:

1. **Skip the Google Drive cell.** Delete or comment out `from google.colab import drive` and `drive.mount(...)`.
2. **Point the paths at the repo's `data/` folder:**
   ```python
   data_path  = "../data/hotel_bookings.csv"          # in the Data Preprocessing cell
   clean_path = "../data/hotel_bookings_cleaned.csv"  # in the save cell
   ```

Then choose **Run All**.

<details>
<summary><b>Requirements</b></summary>

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
ipykernel
```
Python 3.10 or newer is recommended.
</details>

---

## Project structure

```
hotelProject/
├── data/
│   ├── hotel_bookings.csv           # raw dataset (119k bookings)
│   └── hotel_bookings_cleaned.csv   # output of the cleaning step
├── notebook/
│   └── main.ipynb                   # full pipeline: clean → EDA → SMOTE → GA → models → evaluation
├── docs/
│   └── images/                      # charts and animations used in this README
├── requirements.txt
└── README.md
```

---

## Next steps

- **Split before oversampling.** SMOTE currently runs on the full dataset before the train/test split, so the test set contains synthetic rows. Applying SMOTE to the training fold only, for example with an `imblearn` `Pipeline`, would give a stricter estimate of real-world performance.
- **Feed the engineered features into the GA.** `total_stay`, `total_people`, `adr_per_person` and `is_family` are created after the GA's input matrix is built, so the models don't use them yet.
- **Try gradient boosting** (XGBoost or LightGBM) and tune the MLP with cross-validated grid search.
- **Ship it.** Wrap the best model in a small API or Streamlit app that scores a booking the moment it's made.

---

## Team

<table>
  <tr>
    <td align="center"><a href="https://github.com/Seifmakled"><img src="https://github.com/Seifmakled.png" width="80" style="border-radius:50%" alt=""><br><b>Seif Makled</b></a><br><sub>Project setup, structure, final integration</sub></td>
    <td align="center"><a href="https://github.com/shadw245"><img src="https://github.com/shadw245.png" width="80" style="border-radius:50%" alt=""><br><b>Shadw Abdelaziz</b></a><br><sub>Data preprocessing and cleaning</sub></td>
    <td align="center"><a href="https://github.com/ramyslait"><img src="https://github.com/ramyslait.png" width="80" style="border-radius:50%" alt=""><br><b>Ramy</b></a><br><sub>EDA, class balancing, modelling</sub></td>
    <td align="center"><a href="https://github.com/Antoni-Mikhaiel"><img src="https://github.com/Antoni-Mikhaiel.png" width="80" style="border-radius:50%" alt=""><br><b>Antoni Mikhaiel</b></a><br><sub>Team member</sub></td>
  </tr>
</table>

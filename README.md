# IMDb Movie Review Sentiment Analysis

A notebook-based natural language processing project that classifies IMDb movie reviews as positive or negative using a feed-forward neural network built with TensorFlow and Keras.

## Project Objective

The objective is to build and compare neural-network models for binary sentiment classification on movie-review text.

## Dataset

The project uses the Keras IMDb dataset, which contains 50,000 labeled movie reviews split evenly between training and test sets. Reviews are represented using the 10,000 most frequent words and converted into binary bag-of-words vectors.

The dataset is downloaded automatically through Keras when the notebook runs.

## Workflow

1. Inspect the encoded text data.
2. Decode reviews and reconstruct readable text examples.
3. Convert review sequences into binary bag-of-words vectors.
4. Train a baseline neural network.
5. Analyze learning curves.
6. Test L2 regularization.
7. Test dropout regularization.
8. Evaluate models on the test set.

## Modeling Approach

The baseline network contains:

- Two hidden layers with 16 ReLU units each
- One sigmoid output unit
- Adam optimization
- Binary cross-entropy loss

Regularized variants are used to demonstrate alternatives for controlling overfitting.

## Results

Saved notebook results:

| Model | Test Accuracy | Test Loss |
|---|---:|---:|
| Baseline neural network | 88.44% | 0.2964 |
| L2-regularized network | 87.47% | 0.4342 |
| Dropout network | 88.19% | 0.3093 |

The baseline model achieved the highest saved test accuracy, while the regularized models demonstrate alternative approaches for controlling overfitting.

## Key Takeaways

- A compact feed-forward network performs strongly on bag-of-words IMDb sentiment classification.
- L2 and dropout regularization are useful comparison experiments even when the baseline has the highest saved accuracy.
- Learning curves help diagnose overfitting and generalization behavior.

## Repository Structure

```text
movie-review-sentiment-analysis/
|-- .gitignore
|-- GITHUB_UPLOAD.md
|-- LICENSE
|-- README.md
|-- movie_review_sentiment_analysis.ipynb
`-- requirements.txt
```

## Getting Started

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook movie_review_sentiment_analysis.ipynb
```

## Skills Demonstrated

- Natural language processing
- Text preprocessing and vectorization
- Neural-network modeling
- Binary classification
- Regularization and dropout
- Model evaluation
- Learning-curve interpretation

## Notes and Limitations

- The project uses a classic bag-of-words representation rather than sequence models or transformer embeddings.
- Results are based on saved notebook outputs and may vary slightly after rerunning.
